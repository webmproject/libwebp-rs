// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Entropy encoding (Huffman) for webp lossless.

use crate::webp::format_constants::MAX_ALLOWED_CODE_LENGTH;
use libc::c_int;
use std::mem::MaybeUninit;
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
fn optimize_huffman_for_rle(good_for_rle: &mut [u8], counts: &mut [u32]) {
    let mut length = counts.len();
    // 1) Let's make the Huffman code more compatible with rle encoding.
    while length > 0 && counts[length - 1] == 0 {
        length -= 1;
    }
    if length == 0 {
        return; // All zeros.
    }
    good_for_rle[..length].fill(0);
    // 2) Let's mark all population counts that already can be encoded
    // with an rle code.
    {
        // Let's not spoil any of the existing good rle codes.
        // Mark any seq of 0's that is longer as 5 as a good_for_rle.
        // Mark any seq of non-0's that is longer as 7 as a good_for_rle.
        let mut symbol = counts[0];
        let mut stride: usize = 0;
        for i in 0..=length {
            if i == length || counts[i] != symbol {
                if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                    good_for_rle[i - stride..i].fill(1);
                }
                stride = 1;
                if i != length {
                    symbol = counts[i];
                }
            } else {
                stride += 1;
            }
        }
    }
    // 3) Let's replace those population counts that lead to more rle codes.
    {
        let mut stride: u32 = 0;
        let mut limit: u32 = counts[0];
        let mut sum: u32 = 0;
        for i in 0..=length {
            if i == length
                || good_for_rle[i] != 0
                || (i != 0 && good_for_rle[i - 1] != 0)
                || !values_should_be_collapsed_to_stride_average(counts[i] as c_int, limit as c_int)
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
                    counts[i - stride as usize..i].fill(count);
                }
                stride = 0;
                sum = 0;
                if i + 3 < length {
                    // All interesting strides have a count of at least 4,
                    // at least when non-zeros.
                    limit = (counts[i] + counts[i + 1] + counts[i + 2] + counts[i + 3] + 2) / 4;
                } else if i < length {
                    limit = counts[i];
                } else {
                    limit = 0;
                }
            }
            stride += 1;
            if i != length {
                sum += counts[i];
                if stride >= 4 {
                    limit = (sum + stride / 2) / stride;
                }
            }
        }
    }
}

fn set_bit_depths(
    tree: &HuffmanTree,
    pool: &[HuffmanTree],
    bit_depths: &mut [u8],
    level: c_int,
) -> c_int {
    if tree.pool_index_left >= 0 {
        let left_depth =
            set_bit_depths(&pool[tree.pool_index_left as usize], pool, bit_depths, level + 1);
        let right_depth =
            set_bit_depths(&pool[tree.pool_index_right as usize], pool, bit_depths, level + 1);
        left_depth.max(right_depth)
    } else {
        bit_depths[tree.value as usize] = level.try_into().expect("level does not fit in u8");
        level
    }
}

/// Create an optimal Huffman tree.
///
/// (data,length): population counts.
/// tree_limit: maximum bit depth (inclusive) of the codes.
/// bit_depths[]: how many bits are used for the symbol.
///
/// The catch here is that the tree cannot be arbitrarily deep
///
/// count_limit is the value that is to be faked as the minimum value
/// and this minimum value is raised until the tree matches the
/// maximum length requirement.
///
/// See https://en.wikipedia.org/wiki/Huffman_coding
fn generate_optimal_tree(
    histogram: &[u32],
    tree: &mut [MaybeUninit<HuffmanTree>],
    tree_depth_limit: usize,
    bit_depths: &mut [u8],
) {
    debug_assert!(tree_depth_limit > 0);

    let mut tree_size_orig: usize = 0;
    for (j, &histogram_j) in histogram.iter().enumerate() {
        if histogram_j != 0 {
            tree[tree_size_orig].write(HuffmanTree {
                total_count: histogram_j,
                value: j as c_int,
                pool_index_left: -1,
                pool_index_right: -1,
            });
            tree_size_orig += 1;
        }
    }

    if tree_size_orig == 0 {
        // pretty optimal already!
        return;
    }
    if tree_size_orig == 1 {
        // Trivial case: only one element.
        let leaf = unsafe { tree[0].assume_init() };
        bit_depths[leaf.value as usize] = 1;
        return;
    }

    // For block sizes with less than 64k symbols we never need to do a
    // second iteration of this loop.
    debug_assert!(tree_size_orig <= (1 << (tree_depth_limit - 1)));
    let (work_uninit, pool_uninit) = tree.split_at_mut(tree_size_orig);
    let work: &mut [HuffmanTree] = unsafe {
        std::slice::from_raw_parts_mut(work_uninit.as_mut_ptr().cast(), tree_size_orig)
    };

    let mut count_min: u32 = 1;
    loop {
        if count_min > 1 {
            let mut idx: usize = 0;
            for (j, &histogram_j) in histogram.iter().enumerate() {
                if histogram_j != 0 {
                    work[idx] = HuffmanTree {
                        total_count: histogram_j.max(count_min),
                        value: j as c_int,
                        pool_index_left: -1,
                        pool_index_right: -1,
                    };
                    idx += 1;
                }
            }
        }

        // Sort leaves descending by total_count, then ascending by value.
        work.sort_unstable_by(|a, b| {
            b.total_count.cmp(&a.total_count).then_with(|| a.value.cmp(&b.value))
        });

        // Build the Huffman tree via O(N) two-queue merge.
        // Unpopped leaves live in work[0..leaf_end], popped from the back.
        // Internal nodes are written from work[tree_size_orig - 1] downward
        // as leaves are popped (never overlapping unpopped leaves).
        let mut leaf_end: usize = tree_size_orig;
        let mut internal_head: usize = 0;
        let mut internal_tail: usize = 0;
        let mut tree_pool_size: usize = 0;

        for _ in 0..(tree_size_orig - 1) {
            let node1 = if internal_head < internal_tail
                && (leaf_end == 0
                    || work[tree_size_orig - 1 - internal_head].total_count
                        < work[leaf_end - 1].total_count)
            {
                let node = work[tree_size_orig - 1 - internal_head];
                internal_head += 1;
                node
            } else {
                leaf_end -= 1;
                work[leaf_end]
            };
            pool_uninit[tree_pool_size].write(node1);
            tree_pool_size += 1;

            let node2 = if internal_head < internal_tail
                && (leaf_end == 0
                    || work[tree_size_orig - 1 - internal_head].total_count
                        < work[leaf_end - 1].total_count)
            {
                let node = work[tree_size_orig - 1 - internal_head];
                internal_head += 1;
                node
            } else {
                leaf_end -= 1;
                work[leaf_end]
            };
            pool_uninit[tree_pool_size].write(node2);
            tree_pool_size += 1;

            let count = node1.total_count + node2.total_count;
            work[tree_size_orig - 1 - internal_tail] = HuffmanTree {
                total_count: count,
                value: -1,
                pool_index_left: (tree_pool_size - 1) as c_int,
                pool_index_right: (tree_pool_size - 2) as c_int,
            };
            internal_tail += 1;
        }

        let pool: &[HuffmanTree] =
            unsafe { std::slice::from_raw_parts(pool_uninit.as_ptr().cast(), tree_pool_size) };
        let root = &work[tree_size_orig - 1 - internal_head];
        let max_depth = set_bit_depths(root, pool, bit_depths, 0);
        if max_depth as usize <= tree_depth_limit {
            break;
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

/// Get the actual bit values for a tree of bit depths.
fn convert_bit_depths_to_symbols(code_lengths: &[u8], codes: &mut [u16]) {
    // 0 bit-depth means that the symbol does not exist.
    let mut next_code = [0u32; MAX_ALLOWED_CODE_LENGTH + 1];
    let mut depth_count = [0u32; MAX_ALLOWED_CODE_LENGTH + 1];

    for &code_length in code_lengths {
        let cl = code_length as usize;
        debug_assert!(cl <= MAX_ALLOWED_CODE_LENGTH);
        depth_count[cl] += 1;
    }
    depth_count[0] = 0; // ignore unused symbol
    next_code[0] = 0;
    let mut code: u32 = 0;
    for i in 1..=MAX_ALLOWED_CODE_LENGTH {
        code = (code + depth_count[i - 1]) << 1;
        next_code[i] = code;
    }
    for (&code_length, code_out) in code_lengths.iter().zip(codes.iter_mut()) {
        let cl = code_length as usize;
        if cl == 0 {
            *code_out = 0;
        } else {
            *code_out = (next_code[cl] as u16).reverse_bits() >> (16 - cl);
            next_code[cl] += 1;
        }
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
    let (num_symbols, code_lengths_ptr, codes_ptr) = unsafe {
        ((*huff_code).num_symbols, (*huff_code).code_lengths, (*huff_code).codes)
    };
    let num_symbols: usize = num_symbols.try_into().expect("num_symbols does not fit in usize");
    if num_symbols == 0 {
        return;
    }
    let tree_depth_limit: usize =
        tree_depth_limit.try_into().expect("tree_depth_limit does not fit in usize");
    let (hist_slice, rle_slice, tree_slice, code_lengths, codes) = unsafe {
        (
            std::slice::from_raw_parts_mut(histogram, num_symbols),
            std::slice::from_raw_parts_mut(buf_rle, num_symbols),
            std::slice::from_raw_parts_mut(huff_tree.cast::<MaybeUninit<HuffmanTree>>(), 3 * num_symbols),
            std::slice::from_raw_parts_mut(code_lengths_ptr, num_symbols),
            std::slice::from_raw_parts_mut(codes_ptr, num_symbols),
        )
    };
    optimize_huffman_for_rle(rle_slice, hist_slice);
    generate_optimal_tree(hist_slice, tree_slice, tree_depth_limit, code_lengths);
    // Create the actual bit codes for the bit lengths.
    convert_bit_depths_to_symbols(code_lengths, codes);
}
