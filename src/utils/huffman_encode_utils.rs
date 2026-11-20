// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Entropy encoding (Huffman) for webp lossless.

use crate::webp::format_constants::MAX_ALLOWED_CODE_LENGTH;
use libc::{c_int, c_void, memmove, memset};

#[cfg(not(target_os = "windows"))]
use libc::qsort;
// TODO: b/425837989 - Remove this once qsort is replaced with a Rust implementation.
#[cfg(target_os = "windows")]
unsafe extern "C" {
    fn qsort(
        data: *mut c_void,
        size: usize,
        elem_size: usize,
        cmp: Option<unsafe extern "C" fn(*const c_void, *const c_void) -> c_int>,
    ) -> c_void;
}
// -----------------------------------------------------------------------------
// Util function to optimize the symbol map for RLE coding

/// Struct for holding the tree header in coded form.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct HuffmanTreeToken {
    /// value (0..15) or escape code (16,17,18)
    pub code: u8,
    /// extra bits for escape codes
    pub extra_bits: u8,
}

/// Struct to represent the tree codes (depth and bits array).
#[repr(C)]
pub struct HuffmanTreeCode {
    /// Number of symbols.
    pub num_symbols: c_int,
    /// Code lengths of the symbols.
    pub code_lengths: *mut u8,
    /// Symbol Codes.
    pub codes: *mut u16,
}

/// Struct to represent the Huffman tree.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct HuffmanTree {
    /// Symbol frequency.
    total_count: u32,
    /// Symbol value.
    value: c_int,
    /// Index for the left sub-tree.
    pool_index_left: c_int,
    /// Index for the right sub-tree.
    pool_index_right: c_int,
}

/// Heuristics for selecting the stride ranges to collapse.
fn values_should_be_collapsed_to_stride_average(a: c_int, b: c_int) -> bool {
    (a - b).abs() < 4
}

/// Change the population counts in a way that the consequent
/// Huffman tree compression, especially its RLE-part, give smaller output.
fn optimize_huffman_for_rle(length: c_int, good_for_rle: *mut u8, counts: *mut u32) {
    let mut length: usize = length.try_into().expect("length does not fit in usize");
    // 1) Let's make the Huffman code more compatible with rle encoding.
    loop {
        if length == 0 {
            return; // All zeros.
        }
        if unsafe { *counts.add(length - 1) } != 0 {
            // Now counts[0..length - 1] does not have trailing zeros.
            break;
        }
        length -= 1;
    }
    // 2) Let's mark all population counts that already can be encoded
    // with an rle code.
    {
        // Let's not spoil any of the existing good rle codes.
        // Mark any seq of 0's that is longer as 5 as a good_for_rle.
        // Mark any seq of non-0's that is longer as 7 as a good_for_rle.
        let mut symbol = unsafe { *counts.add(0) };
        let mut stride: u32 = 0;
        for i in 0..(length + 1) {
            if i == length || unsafe { *counts.add(i) } != symbol {
                if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                    for k in 0..stride.try_into().expect("stride does not fit in usize") {
                        unsafe {
                            *good_for_rle.add(i - k - 1) = 1;
                        }
                    }
                }
                stride = 1;
                if i != length {
                    symbol = unsafe { *counts.add(i) };
                }
            } else {
                stride += 1;
            }
        }
    }
    // 3) Let's replace those population counts that lead to more rle codes.
    {
        let mut stride: u32 = 0;
        let mut limit: u32 = unsafe { *counts.add(0) };
        let mut sum: u32 = 0;
        for i in 0..length + 1 {
            if i == length
                || unsafe { *good_for_rle.add(i) } != 0
                || (i != 0 && unsafe { *good_for_rle.add(i - 1) } != 0)
                || !values_should_be_collapsed_to_stride_average(
                    unsafe { *counts.add(i) }.try_into().expect("counts[i] does not fit in c_int"),
                    limit.try_into().expect("limit does not fit in c_int"),
                )
            {
                if stride >= 4 || (stride >= 3 && sum == 0) {
                    // The stride must end, collapse what we have, if we have enough (4).
                    let mut count = (sum + stride / 2) / stride;
                    if count < 1 {
                        count = 1;
                    }
                    if sum == 0 {
                        // Don't make an all zeros stride to be upgraded to ones.
                        count = 0;
                    }
                    for k in 0..stride.try_into().expect("stride does not fit in usize") {
                        // We don't want to change value at counts[i],
                        // that is already belonging to the next stride. Thus - 1.
                        unsafe {
                            *counts.add(i - k - 1) = count;
                        }
                    }
                }
                stride = 0;
                sum = 0;
                if i + 3 < length {
                    // All interesting strides have a count of at least 4,
                    // at least when non-zeros.
                    unsafe {
                        limit = (*counts.add(i)
                            + *counts.add(i + 1)
                            + *counts.add(i + 2)
                            + *counts.add(i + 3)
                            + 2)
                            / 4;
                    }
                } else if i < length {
                    limit = unsafe { *counts.add(i) };
                } else {
                    limit = 0;
                }
            }
            stride += 1;
            if i != length {
                sum += unsafe { *counts.add(i) };
                if stride >= 4 {
                    limit = (sum + stride / 2) / stride;
                }
            }
        }
    }
}

/// A comparer function for two Huffman trees: sorts first by 'total count'
/// (more comes first), and then by 'value' (more comes first).
unsafe extern "C" fn compare_huffman_trees(ptr1: *const c_void, ptr2: *const c_void) -> c_int {
    let t1 = ptr1.cast::<HuffmanTree>();
    let t2 = ptr2.cast::<HuffmanTree>();
    if unsafe { (*t1).total_count > (*t2).total_count } {
        return -1;
    } else if unsafe { (*t1).total_count < (*t2).total_count } {
        return 1;
    } else {
        debug_assert!(unsafe { (*t1).value != (*t2).value });
        return if unsafe { (*t1).value < (*t2).value } { -1 } else { 1 };
    }
}

fn set_bit_depths(
    tree: *const HuffmanTree,
    pool: *const HuffmanTree,
    bit_depths: *mut u8,
    level: c_int,
) {
    if unsafe { (*tree).pool_index_left >= 0 } {
        set_bit_depths(
            unsafe {
                pool.add(
                    (*tree)
                        .pool_index_left
                        .try_into()
                        .expect("tree.pool_index_left does not fit in usize"),
                )
            },
            pool,
            bit_depths,
            level + 1,
        );
        set_bit_depths(
            unsafe {
                pool.add(
                    (*tree)
                        .pool_index_right
                        .try_into()
                        .expect("tree.pool_index_right does not fit in usize"),
                )
            },
            pool,
            bit_depths,
            level + 1,
        );
    } else {
        unsafe {
            *bit_depths.add((*tree).value.try_into().expect("tree.value does not fit in usize")) =
                level.try_into().expect("level does not fit in u8");
        }
    }
}

/// Create an optimal Huffman tree.
///
/// (data,length): population counts.
/// tree_limit: maximum bit depth (inclusive) of the codes.
/// bit_depths[]: how many bits are used for the symbol.
///
/// Returns 0 when an error has occurred.
///
/// The catch here is that the tree cannot be arbitrarily deep
///
/// count_limit is the value that is to be faked as the minimum value
/// and this minimum value is raised until the tree matches the
/// maximum length requirement.
///
/// This algorithm is not of excellent performance for very long data blocks,
/// especially when population counts are longer than 2**tree_limit, but
/// we are not planning to use this with extremely long blocks.
///
/// See https://en.wikipedia.org/wiki/Huffman_coding
fn generate_optimal_tree(
    histogram: *const u32,
    histogram_size: c_int,
    tree: *mut HuffmanTree,
    tree_depth_limit: c_int,
    bit_depths: *mut u8,
) {
    let histogram_size: usize =
        histogram_size.try_into().expect("histogram_size does not fit in usize");
    let tree_depth_limit: usize =
        tree_depth_limit.try_into().expect("tree_depth_limit does not fit in usize");
    debug_assert!(tree_depth_limit > 0);

    let tree_size_orig: usize =
        (0..histogram_size).filter(|&i| unsafe { *histogram.add(i) } != 0).count();

    if tree_size_orig == 0 {
        // pretty optimal already!
        return;
    }

    let tree_pool = unsafe { tree.add(tree_size_orig) };

    // For block sizes with less than 64k symbols we never need to do a
    // second iteration of this loop.
    // If we actually start running inside this loop a lot, we would perhaps
    // be better off with the Katajainen algorithm.
    debug_assert!(tree_size_orig <= (1 << (tree_depth_limit - 1)));
    let mut count_min = 1;
    loop {
        let mut tree_size = tree_size_orig;
        // We need to pack the Huffman tree in tree_depth_limit bits.
        // So, we try by faking histogram entries to be at least 'count_min'.
        let mut idx: usize = 0;
        for j in 0..histogram_size {
            let histogram_j = unsafe { *histogram.add(j) };
            let tree_idx = unsafe { tree.add(idx) };
            if histogram_j != 0 {
                let count = if histogram_j < count_min { count_min } else { histogram_j };
                unsafe {
                    (*tree_idx).total_count = count;
                    (*tree_idx).value = j.try_into().expect("j does not fit in c_int");
                    (*tree_idx).pool_index_left = -1;
                    (*tree_idx).pool_index_right = -1;
                }
                idx += 1;
            }
        }

        // Build the Huffman tree.
        unsafe {
            qsort(
                tree.cast::<c_void>(),
                tree_size,
                std::mem::size_of_val(&*tree),
                Some(compare_huffman_trees),
            );
        }

        if tree_size > 1 {
            // Normal case.
            let mut tree_pool_size: usize = 0;
            while tree_size > 1 {
                // Finish when we have only one root.
                unsafe {
                    *tree_pool.add(tree_pool_size) = *tree.add(tree_size - 1);
                }
                tree_pool_size += 1;
                unsafe {
                    *tree_pool.add(tree_pool_size) = *tree.add(tree_size - 2);
                }
                tree_pool_size += 1;
                let count = unsafe {
                    (*tree_pool.add(tree_pool_size - 1)).total_count
                        + (*tree_pool.add(tree_pool_size - 2)).total_count
                };
                tree_size -= 2;
                {
                    // Search for the insertion point.
                    let k = (0..tree_size)
                        .find(|&i| unsafe { (*tree.add(i)).total_count } <= count)
                        .unwrap_or(tree_size);
                    unsafe {
                        memmove(
                            tree.add(k + 1).cast::<c_void>(),
                            tree.add(k).cast::<c_void>(),
                            (tree_size - k) * std::mem::size_of_val(&*tree),
                        );
                        let tree_k = tree.add(k);
                        (*tree_k).total_count = count;
                        (*tree_k).value = -1;

                        (*tree_k).pool_index_left = (tree_pool_size - 1)
                            .try_into()
                            .expect("tree_pool_size - 1 does not fit in c_int");
                        (*tree_k).pool_index_right = (tree_pool_size - 2)
                            .try_into()
                            .expect("tree_pool_size - 2 does not fit in c_int");
                    }
                    tree_size = tree_size + 1;
                }
            }
            set_bit_depths(unsafe { tree.add(0) }, tree_pool, bit_depths, 0);
        } else if tree_size == 1 {
            // Trivial case: only one element.
            unsafe {
                *bit_depths
                    .add((*tree.add(0)).value.try_into().expect("value does not fit in usize")) = 1;
            }
        }

        {
            // Test if this Huffman tree satisfies our 'tree_depth_limit' criteria.
            let mut max_depth = unsafe { *bit_depths.add(0) };
            for j in 1..histogram_size {
                if max_depth < unsafe { *bit_depths.add(j) } {
                    max_depth = unsafe { *bit_depths.add(j) };
                }
            }
            if usize::from(max_depth) <= tree_depth_limit {
                break;
            }
        }

        count_min *= 2;
    }
}

// -----------------------------------------------------------------------------
// Coding of the Huffman tree values

fn code_repeated_values(
    mut repetitions: c_int,
    mut tokens: *mut HuffmanTreeToken,
    value: c_int,
    prev_value: c_int,
) -> *mut HuffmanTreeToken {
    debug_assert!(
        usize::try_from(value).expect("value does not fit in usize") <= MAX_ALLOWED_CODE_LENGTH
    );
    if value != prev_value {
        unsafe {
            (*tokens).code = value.try_into().expect("value does not fit in u8");
            (*tokens).extra_bits = 0;
            tokens = tokens.add(1);
        }
        repetitions -= 1;
    }
    while repetitions >= 1 {
        if repetitions < 3 {
            for _i in 0..repetitions {
                unsafe {
                    (*tokens).code = value.try_into().expect("value does not fit in u8");
                    (*tokens).extra_bits = 0;
                    tokens = tokens.add(1);
                }
            }
            break;
        } else if repetitions < 7 {
            unsafe {
                (*tokens).code = 16;
                (*tokens).extra_bits =
                    (repetitions - 3).try_into().expect("repetitions - 3 does not fit in u8");
                tokens = tokens.add(1);
            }
            break;
        } else {
            unsafe {
                (*tokens).code = 16;
                (*tokens).extra_bits = 3;
                tokens = tokens.add(1);
            }
            repetitions -= 6;
        }
    }
    return tokens;
}

fn code_repeated_zeros(
    mut repetitions: c_int,
    mut tokens: *mut HuffmanTreeToken,
) -> *mut HuffmanTreeToken {
    while repetitions >= 1 {
        if repetitions < 3 {
            for _i in 0..repetitions {
                unsafe {
                    (*tokens).code = 0; // 0-value
                    (*tokens).extra_bits = 0;
                    tokens = tokens.add(1);
                }
            }
            break;
        } else if repetitions < 11 {
            unsafe {
                (*tokens).code = 17;
                (*tokens).extra_bits =
                    (repetitions - 3).try_into().expect("repetitions - 3 does not fit in u8");
                tokens = tokens.add(1);
            }
            break;
        } else if repetitions < 139 {
            unsafe {
                (*tokens).code = 18;
                (*tokens).extra_bits =
                    (repetitions - 11).try_into().expect("repetitions - 11 does not fit in u8");
                tokens = tokens.add(1);
            }
            break;
        } else {
            unsafe {
                (*tokens).code = 18;
                (*tokens).extra_bits = 0x7f; // 138 repeated 0s
                tokens = tokens.add(1);
            }
            repetitions -= 138;
        }
    }
    return tokens;
}

/// Turn the Huffman tree into a token sequence.
///
/// Returns the number of tokens used.
pub fn vp8l_create_compressed_huffman_tree(
    tree: *const HuffmanTreeCode,
    tokens: *mut HuffmanTreeToken,
    max_tokens: c_int,
) -> c_int {
    let mut current_token = tokens;
    let starting_token = tokens;
    let ending_token =
        unsafe { tokens.add(max_tokens.try_into().expect("max_tokens does not fit in usize")) };
    let depth_size: usize =
        unsafe { (*tree).num_symbols.try_into().expect("depth_size does not fit in usize") };
    let mut prev_value: c_int = 8; // 8 is the initial value for rle.
    let mut i: usize = 0;
    debug_assert!(!tokens.is_null());
    while i < depth_size {
        let value = unsafe { *(*tree).code_lengths.add(i) };
        let mut k = i + 1;
        while k < depth_size && unsafe { *(*tree).code_lengths.add(k) } == value {
            k += 1;
        }
        let runs = k - i;
        if value == 0 {
            let runs: c_int = runs.try_into().expect("runs does not fit in c_int");
            current_token = code_repeated_zeros(runs, current_token);
        } else {
            let runs: c_int = runs.try_into().expect("runs does not fit in c_int");
            let value: c_int = value.try_into().expect("value does not fit in c_int");
            current_token = code_repeated_values(runs, current_token, value, prev_value);
            prev_value = value;
        }
        i += runs;
        debug_assert!(current_token <= ending_token);
    }
    return unsafe {
        current_token
            .offset_from(starting_token)
            .try_into()
            .expect("current_token - starting_token does not fit in c_int")
    };
}

// -----------------------------------------------------------------------------

/// Pre-reversed 4-bit values.
const REVERSED_BITS: [u8; 16] =
    [0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf];

fn reverse_bits(num_bits: c_int, mut bits: u32) -> u32 {
    let num_bits: usize = num_bits.try_into().expect("num_bits does not fit in usize");

    let mut retval = 0;
    for step in (0..num_bits).step_by(4) {
        let i = step + 4;
        let reversed_bits =
            REVERSED_BITS[usize::try_from(bits & 0xf).expect("bits & 0xf does not fit in usize")];
        retval |= u32::from(reversed_bits) << (MAX_ALLOWED_CODE_LENGTH + 1 - i);
        bits >>= 4;
    }
    retval >>= MAX_ALLOWED_CODE_LENGTH + 1 - num_bits;
    return retval;
}

/// Get the actual bit values for a tree of bit depths.
fn convert_bit_depths_to_symbols(tree: *const HuffmanTreeCode) {
    // 0 bit-depth means that the symbol does not exist.
    let mut next_code = [0u32; MAX_ALLOWED_CODE_LENGTH + 1];
    let mut depth_count = [0 as c_int; MAX_ALLOWED_CODE_LENGTH + 1];

    debug_assert!(!tree.is_null());
    let len: usize =
        unsafe { (*tree).num_symbols }.try_into().expect("num_symbols does not fit in usize");
    for i in 0..len {
        let code_length: usize = unsafe { *(*tree).code_lengths.add(i) }
            .try_into()
            .expect("code_lengths does not fit in usize");
        debug_assert!(code_length <= MAX_ALLOWED_CODE_LENGTH);
        depth_count[code_length] += 1;
    }
    depth_count[0] = 0; // ignore unused symbol
    next_code[0] = 0;
    {
        let mut code: u32 = 0;
        for i in 1..=MAX_ALLOWED_CODE_LENGTH {
            let depth_count_i_1: u32 =
                depth_count[i - 1].try_into().expect("depth_count[i-1] does not fit in c_int");
            code = (code + depth_count_i_1) << 1;
            next_code[i] = code;
        }
    }
    for i in 0..len {
        let code_length: usize = unsafe { *(*tree).code_lengths.add(i) }
            .try_into()
            .expect("code_lengths does not fit in usize");

        // The following code relies on the fact that converting a u32 to a u16 only copies the
        // lower 2 bytes of the u32.
        unsafe {
            *(*tree).codes.add(i) = reverse_bits(
                code_length.try_into().expect("code_length does not fit in c_int"),
                next_code[code_length],
            ) as u16;
        }
        next_code[code_length] += 1;
    }
}

// -----------------------------------------------------------------------------
// Main entry point

/// Create an optimized tree, and tokenize it.
///
/// 'buf_rle' and 'huff_tree' are pre-allocated and the 'tree' is the constructed
/// huffman code tree.
pub fn vp8l_create_huffman_tree(
    histogram: *mut u32,
    tree_depth_limit: c_int,
    buf_rle: *mut u8,
    huff_tree: *mut HuffmanTree,
    huff_code: *mut HuffmanTreeCode,
) {
    let num_symbols = unsafe { (*huff_code).num_symbols };
    let size = usize::try_from(num_symbols).expect("num_symbols does not fit in usize")
        * unsafe { std::mem::size_of_val(&*buf_rle) };
    unsafe {
        memset(buf_rle.cast::<c_void>(), 0, size);
    }
    optimize_huffman_for_rle(num_symbols, buf_rle, histogram);
    generate_optimal_tree(histogram, num_symbols, huff_tree, tree_depth_limit, unsafe {
        (*huff_code).code_lengths
    });
    // Create the actual bit codes for the bit lengths.
    convert_bit_depths_to_symbols(huff_code);
}
