// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Utilities for palette analysis.

use crate::dsp::vp8l_sub_pixels;
use crate::utils::{try_vec_filled, vp8l_hash_pix, webp_mem_to_u32, PaletteSorting};
use crate::webp::encode::WebPPicture;
use crate::webp::format_constants::MAX_PALETTE_SIZE;
use libc::{c_int, c_void, memcpy};
use std::mem::size_of;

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

// Palette reordering for smaller sum of deltas (and for smaller storage).

unsafe extern "C" fn palette_compare_colors_for_qsort(
    p1: *const c_void,
    p2: *const c_void,
) -> c_int {
    let a = webp_mem_to_u32(p1 as *const u8);
    let b = webp_mem_to_u32(p2 as *const u8);
    debug_assert!(a != b);
    if a < b {
        -1
    } else {
        1
    }
}

fn palette_component_distance(v: u32) -> u32 {
    if v <= 128 {
        v
    } else {
        256 - v
    }
}

// Computes a value that is related to the entropy created by the
// palette entry diff.
//
// Note that the last & 0xff is a no-operation in the next statement, but
// removed by most compilers and is here only for regularity of the code.
fn palette_color_distance(col1: u32, col2: u32) -> u32 {
    let diff = vp8l_sub_pixels(col1, col2) as u32;
    const MORE_WEIGHT_FOR_RGB_THAN_FOR_ALPHA: u32 = 9;
    let mut score = palette_component_distance((diff >> 0) & 0xff) as u32;
    score += palette_component_distance((diff >> 8) & 0xff);
    score += palette_component_distance((diff >> 16) & 0xff);
    score *= MORE_WEIGHT_FOR_RGB_THAN_FOR_ALPHA;
    score += palette_component_distance((diff >> 24) & 0xff);
    return score;
}

unsafe fn swap_color(col1: *mut u32, col2: *mut u32) {
    unsafe {
        let tmp = *col1;
        *col1 = *col2;
        *col2 = tmp;
    }
}

/// Returns the index of 'color' in the sorted palette 'sorted' of size
/// 'num_colors'.
pub fn search_color_no_idx(sorted: *const u32, color: u32, num_colors: c_int) -> c_int {
    #![allow(non_snake_case)]
    let mut low: c_int = 0;
    let mut hi = num_colors;
    if unsafe { *sorted.wrapping_add(low as usize) } == color {
        return low;
    }
    // loop invariant: sorted[low] != color
    loop {
        let mid = (low + hi) >> 1;
        if unsafe { *sorted.wrapping_add(mid as usize) } == color {
            return mid;
        } else if unsafe { *sorted.wrapping_add(mid as usize) } < color {
            low = mid;
        } else {
            hi = mid;
        }
    }
}

/// Sort palette in increasing order and prepare an inverse mapping array.
pub fn prepare_map_to_palette(
    palette: *const u32,
    num_colors: u32,
    sorted: *mut u32,
    idx_map: *mut u32,
) {
    #![allow(non_snake_case)]
    unsafe {
        memcpy(
            sorted as *mut c_void,
            palette as *const c_void,
            num_colors as usize * size_of::<u32>(),
        );
        qsort(
            sorted as *mut c_void,
            num_colors as usize,
            size_of::<u32>(),
            Some(palette_compare_colors_for_qsort),
        );
    }
    for i in 0..num_colors {
        unsafe {
            *idx_map.wrapping_add(search_color_no_idx(
                sorted,
                *palette.wrapping_add(i as usize),
                num_colors as c_int,
            ) as usize) = i;
        }
    }
}

//------------------------------------------------------------------------------

const COLOR_HASH_SIZE: usize = MAX_PALETTE_SIZE * 4;
const COLOR_HASH_RIGHT_SHIFT: usize = 22; // 32 - log2(COLOR_HASH_SIZE).

// Returns count of unique colors in 'pic', assuming pic->use_argb is true.
// If the unique color count is more than MAX_PALETTE_SIZE, returns
// MAX_PALETTE_SIZE+1.
// If 'palette' is not NULL and the number of unique colors is less than or
// equal to MAX_PALETTE_SIZE, also outputs the actual unique colors into
// 'palette' in a sorted order. Note: 'palette' is assumed to be an array
// already allocated with at least MAX_PALETTE_SIZE elements.

pub fn get_color_palette(pic: *const WebPPicture, palette: *mut u32) -> c_int {
    #![allow(non_snake_case)]
    debug_assert!(!pic.is_null());
    debug_assert!(unsafe { (*pic).use_argb != 0 });

    let mut num_colors: usize = 0;
    let mut in_use = [0u8; COLOR_HASH_SIZE];
    let mut colors = [0u32; COLOR_HASH_SIZE];
    let mut argb = unsafe { (*pic).argb };
    let width = unsafe { (*pic).width };
    let height = unsafe { (*pic).height };
    let mut last_pix = unsafe { !(*argb.wrapping_add(0)) }; // so we're sure that last_pix !=
                                                            // argb[0]

    for _ in 0..height {
        for x in 0..width {
            if unsafe { *argb.wrapping_add(x as usize) } == last_pix {
                continue;
            }
            last_pix = unsafe { *argb.wrapping_add(x as usize) };
            let mut key = vp8l_hash_pix(last_pix, COLOR_HASH_RIGHT_SHIFT as i32) as usize;
            loop {
                if in_use[key] == 0 {
                    colors[key] = last_pix;
                    in_use[key] = 1;
                    num_colors += 1;
                    if num_colors > MAX_PALETTE_SIZE {
                        return MAX_PALETTE_SIZE as c_int + 1; // Exact count not needed.
                    }
                    break;
                } else if colors[key] == last_pix {
                    break; // The color is already there.
                } else {
                    // Some other color sits here, so do linear conflict resolution.
                    key += 1;
                    key &= COLOR_HASH_SIZE - 1; // Key mask.
                }
            }
        }
        argb = unsafe { argb.offset((*pic).argb_stride as isize) };
    }

    if !palette.is_null() {
        // Fill the colors into palette.
        num_colors = 0;
        for i in 0..COLOR_HASH_SIZE {
            if in_use[i] != 0 {
                unsafe { *palette.wrapping_add(num_colors) = colors[i] };
                num_colors += 1;
            }
        }
        unsafe {
            qsort(
                palette as *mut c_void,
                num_colors,
                size_of::<u32>(),
                Some(palette_compare_colors_for_qsort),
            );
        }
    }

    num_colors as c_int
}

// -----------------------------------------------------------------------------

/// The palette has been sorted by alpha. This function checks if the other
/// components of the palette have a monotonic development with regards to
/// position in the palette. If all have monotonic development, there is
/// no benefit to re-organize them greedily. A monotonic development
/// would be spotted in green-only situations (like lossy alpha) or gray-scale
/// images.
fn palette_has_non_monotonous_deltas(palette: *const u32, num_colors: u32) -> bool {
    let mut predict = 0x000000u32;
    let mut sign_found = 0x00u8;
    for i in 0..num_colors {
        let diff = vp8l_sub_pixels(unsafe { *palette.wrapping_add(i as usize) }, predict) as u32;
        let rd = ((diff >> 16) & 0xff) as u8;
        let gd = ((diff >> 8) & 0xff) as u8;
        let bd = ((diff >> 0) & 0xff) as u8;
        if rd != 0x00 {
            sign_found |= if rd < 0x80 { 1 } else { 2 };
        }
        if gd != 0x00 {
            sign_found |= if gd < 0x80 { 8 } else { 16 };
        }
        if bd != 0x00 {
            sign_found |= if bd < 0x80 { 64 } else { 128 };
        }
        predict = unsafe { *palette.wrapping_add(i as usize) };
    }
    return (sign_found & (sign_found << 1)) != 0; // two consequent signs.
}

fn palette_sort_minimize_deltas(
    palette_sorted: *const u32,
    mut num_colors: u32,
    palette: *mut u32,
) {
    let mut predict = 0x00000000;
    unsafe {
        memcpy(
            palette as *mut c_void,
            palette_sorted as *const c_void,
            num_colors as usize * size_of::<u32>(),
        )
    };
    if !palette_has_non_monotonous_deltas(palette_sorted, num_colors) {
        return;
    };
    // Find greedily always the closest color of the predicted color to minimize
    // deltas in the palette. This reduces storage needs since the
    // palette is stored with delta encoding.
    if num_colors > 17 {
        if unsafe { *palette } == 0 {
            num_colors -= 1;
            unsafe { swap_color(palette.wrapping_add(num_colors as usize), palette) };
        }
    }
    for i in 0..num_colors {
        let mut best_ix = i;
        let mut best_score = !0u32;
        for k in i..num_colors {
            let cur_score =
                palette_color_distance(unsafe { *palette.wrapping_add(k as usize) }, predict);
            if best_score > cur_score {
                best_score = cur_score;
                best_ix = k;
            }
        }
        unsafe {
            swap_color(palette.wrapping_add(best_ix as usize), palette.wrapping_add(i as usize))
        };
        predict = unsafe { *palette.wrapping_add(i as usize) };
    }
}

// -----------------------------------------------------------------------------
// Modified Zeng method from "A Survey on Palette Reordering
// Methods for Improving the Compression of Color-Indexed Images" by Armando J.
// Pinho and Antonio J. R. Neves.

/// Finds the biggest cooccurrence in the matrix.
fn co_occurrence_find_max(cooccurrence: *const u32, num_colors: u32, c1: *mut u8, c2: *mut u8) {
    // Find the index that is most frequently located adjacent to other
    // (different) indexes.
    let mut best_sum = 0u32;
    unsafe {
        *c1 = 0u8;
    }
    for i in 0..num_colors {
        let mut sum = 0u32;
        for j in 0..num_colors {
            sum += unsafe {
                *cooccurrence.wrapping_add(i as usize * num_colors as usize + j as usize)
            };
        }
        if sum > best_sum {
            best_sum = sum;
            unsafe {
                *c1 = i as u8;
            }
        }
    }
    // Find the index that is most frequently found adjacent to *c1.
    unsafe {
        *c2 = 0u8;
    }
    let mut best_cooccurrence = 0u32;
    for i in 0..num_colors {
        let cooc =
            unsafe { *cooccurrence.wrapping_add(*c1 as usize * num_colors as usize + i as usize) };
        if cooc > best_cooccurrence {
            best_cooccurrence = cooc;
            unsafe {
                *c2 = i as u8;
            }
        }
    }
    debug_assert!(unsafe { *c1 != *c2 });
}

/// Builds the cooccurrence matrix.
fn co_occurrence_build(
    pic: *const WebPPicture,
    palette: *const u32,
    num_colors: u32,
    cooccurrence: *mut u32,
) -> c_int {
    let width = unsafe { (*pic).width } as usize;
    let height = unsafe { (*pic).height } as usize;
    let mut src = unsafe { (*pic).argb };
    let mut prev_pix = unsafe { !*src };
    let mut prev_idx = 0u32;
    let mut idx_map = [0u32; MAX_PALETTE_SIZE];
    let mut palette_sorted = [0u32; MAX_PALETTE_SIZE];
    let Some(mut lines) = try_vec_filled(2 * width, 0) else {
        return 0;
    };
    // `lines` must outlive `line_top` and `line_current`; do not move/reallocate `lines` until
    // the loop finishes.
    let mut line_top = lines.as_mut_ptr();
    // SAFETY: `lines` has length `2 * width`, so `add(width)` is in-bounds and points to the
    // second row of `width` `u32` elements.
    let mut line_current = unsafe { lines.as_mut_ptr().add(width) };
    prepare_map_to_palette(palette, num_colors, palette_sorted.as_mut_ptr(), idx_map.as_mut_ptr());
    for y in 0..height {
        for x in 0..width {
            let pix = unsafe { *src.add(x) };
            if pix != prev_pix {
                prev_idx =
                    idx_map[search_color_no_idx(palette_sorted.as_ptr(), pix, num_colors as c_int)
                        as usize];
                prev_pix = pix;
            }
            unsafe {
                *line_current.add(x) = prev_idx;
            }
            // 4-connectivity is what works best as mentioned in "On the relation
            // between Memon's and the modified Zeng's palette reordering methods".
            if x > 0 && prev_idx != unsafe { *line_current.add(x - 1) } {
                let left_idx = unsafe { *line_current.add(x - 1) };
                unsafe {
                    *cooccurrence
                        .add(prev_idx as usize * num_colors as usize + left_idx as usize) += 1;
                }
                unsafe {
                    *cooccurrence
                        .add(left_idx as usize * num_colors as usize + prev_idx as usize) += 1;
                }
            }
            if y > 0 && prev_idx != unsafe { *line_top.add(x) } {
                let top_idx = unsafe { *line_top.add(x) };
                unsafe {
                    *cooccurrence
                        .add(prev_idx as usize * num_colors as usize + top_idx as usize) += 1;
                }
                unsafe {
                    *cooccurrence
                        .add(top_idx as usize * num_colors as usize + prev_idx as usize) += 1;
                }
            }
        }
        let line_tmp = line_top;
        line_top = line_current;
        line_current = line_tmp;
        src = unsafe { src.offset((*pic).argb_stride as isize) };
    }
    1
}

#[derive(Default, Clone, Copy)]
struct Sum {
    index: u8,
    sum: u32,
}

fn palette_sort_modified_zeng(
    pic: *const WebPPicture,
    palette_in: *const u32,
    num_colors: u32,
    palette: *mut u32,
) -> c_int {
    let mut remapping = [0u8; MAX_PALETTE_SIZE];
    let mut sums = [Sum::default(); MAX_PALETTE_SIZE];
    // TODO(vrabaud) check whether one color images should use palette or not.
    if num_colors <= 1 {
        return 1;
    }
    // Build the co-occurrence matrix.
    let total_elements = (num_colors as usize) * (num_colors as usize);
    let Some(mut cooccurrence_vec) = try_vec_filled(total_elements, 0) else {
        return 0;
    };
    // `cooccurrence_vec` must outlive `cooccurrence`; do not move/reallocate `cooccurrence_vec`
    // while `cooccurrence` is in use.
    let cooccurrence = cooccurrence_vec.as_mut_ptr();
    if co_occurrence_build(pic, palette_in, num_colors, cooccurrence) == 0 {
        return 0;
    }

    // Initialize the mapping list with the two best indices.
    co_occurrence_find_max(
        cooccurrence,
        num_colors,
        &mut remapping[0] as *mut u8,
        &mut remapping[1] as *mut u8,
    );

    // We need to append and prepend to the list of remapping. To this end, we
    // actually define the next start/end of the list as indices in a vector (with
    // a wrap around when the end is reached).
    let mut first: usize = 0;
    let mut last: usize = 1;
    let mut num_sums = num_colors - 2; // -2 because we know the first two values
    if num_sums > 0 {
        // Initialize the sums with the first two remappings and find the best one
        let mut best_sum_idx = 0;
        sums[best_sum_idx].index = 0;
        sums[best_sum_idx].sum = 0;
        let mut j = 0;
        for i in 0..num_colors {
            if i == remapping[0] as u32 || i == remapping[1] as u32 {
                continue;
            }
            sums[j].index = i as u8;
            sums[j].sum = unsafe {
                *cooccurrence.wrapping_add(i as usize * num_colors as usize + remapping[0] as usize)
                    + *cooccurrence
                        .wrapping_add(i as usize * num_colors as usize + remapping[1] as usize)
            };
            if sums[j].sum > sums[best_sum_idx].sum {
                best_sum_idx = j;
            };
            j += 1;
        }

        while num_sums > 0 {
            let best_index = sums[best_sum_idx].index;
            // Compute delta to know if we need to prepend or append the best index.
            let mut delta = 0;
            let n = num_colors - num_sums;
            let ind = first;
            j = 0;
            while (ind + j) % num_colors as usize != last + 1 {
                let l_j = remapping[(ind + j) % num_colors as usize] as u16;
                delta += (n as i32 - 1 - 2 * j as i32)
                    * unsafe {
                        *cooccurrence
                            .wrapping_add(best_index as usize * num_colors as usize + l_j as usize)
                            as i32
                    };
                j += 1;
            }
            if delta > 0 {
                first = if first == 0 { num_colors as usize - 1 } else { first - 1 };
                remapping[first] = best_index;
            } else {
                last += 1;
                remapping[last] = best_index;
            }
            // Remove best_sum from sums.
            sums[best_sum_idx] = sums[num_sums as usize - 1].clone();
            num_sums -= 1;
            // Update all the sums and find the best one.
            best_sum_idx = 0;
            for i in 0..num_sums {
                sums[i as usize].sum += unsafe {
                    *cooccurrence.wrapping_add(
                        best_index as usize * num_colors as usize + sums[i as usize].index as usize,
                    )
                };
                if sums[i as usize].sum > sums[best_sum_idx].sum {
                    best_sum_idx = i as usize;
                };
            }
        }
    }
    debug_assert!((last + 1) % num_colors as usize == first);

    // Re-map the palette.
    for i in 0..num_colors {
        unsafe {
            *palette.wrapping_add(i as usize) = *palette_in
                .wrapping_add(remapping[(first + i as usize) % num_colors as usize] as usize);
        }
    }
    1
}

// -----------------------------------------------------------------------------

/// Sorts the palette according to the criterion defined by 'method'.
/// 'palette_sorted' is the input palette sorted lexicographically, as done in
/// prepare_map_to_palette. Returns 0 on memory allocation error.
/// For kSortedDefault and kMinimizeDelta methods, 0 (if present) is set as the
/// last element to optimize later storage.
pub fn palette_sort(
    method: PaletteSorting,
    pic: *const WebPPicture,
    palette_sorted: *const u32,
    num_colors: u32,
    palette: *mut u32,
) -> c_int {
    match method {
        PaletteSorting::SortedDefault => {
            if unsafe { *palette_sorted } == 0 && num_colors > 17 {
                unsafe {
                    memcpy(
                        palette as *mut c_void,
                        palette_sorted.wrapping_add(1) as *const c_void,
                        (num_colors - 1) as usize * size_of::<u32>(),
                    )
                };
                unsafe { *palette.wrapping_add(num_colors as usize - 1) = 0 };
            } else {
                unsafe {
                    memcpy(
                        palette as *mut c_void,
                        palette_sorted as *const c_void,
                        num_colors as usize * size_of::<u32>(),
                    );
                }
            }
            1
        }
        PaletteSorting::MinimizeDelta => {
            palette_sort_minimize_deltas(palette_sorted, num_colors, palette);
            1
        }
        PaletteSorting::ModifiedZeng => {
            palette_sort_modified_zeng(pic, palette_sorted, num_colors, palette)
        }
        PaletteSorting::UnusedPalette | PaletteSorting::PaletteSortingNum => unreachable!(),
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{
        get_color_palette, palette_sort, prepare_map_to_palette, search_color_no_idx,
        PaletteSorting,
    };
    use crate::enc::{WebPPictureAlloc, WebPPictureFree};
    use crate::webp::encode::{webp_picture_init, WebPPicture};
    use crate::webp::format_constants::MAX_PALETTE_SIZE;
    use googletest::prelude::*;
    use std::mem;
    use std::os::raw::c_void;
    use std::ptr;

    /// Helper to create and destroy a WebPPicture.
    struct Picture {
        pic: WebPPicture,
    }

    impl Picture {
        fn new(width: i32, height: i32, pixels: &[u32]) -> Self {
            assert_eq!((width as usize) * (height as usize), pixels.len());
            let mut pic: WebPPicture = unsafe { mem::zeroed() };
            assert_that!(webp_picture_init(&mut pic), eq(1));
            pic.width = width;
            pic.height = height;
            pic.use_argb = 1;
            if width > 0 && height > 0 {
                unsafe {
                    assert_that!(WebPPictureAlloc(&mut pic), eq(1));
                    if !pixels.is_empty() {
                        ptr::copy_nonoverlapping(pixels.as_ptr(), pic.argb, pixels.len());
                    }
                }
            }
            Self { pic }
        }
    }

    impl Drop for Picture {
        fn drop(&mut self) {
            if self.pic.width > 0 && self.pic.height > 0 {
                unsafe { WebPPictureFree(&mut self.pic) };
            }
        }
    }

    #[gtest]
    fn test_get_color_palette_simple() -> Result<()> {
        let pixels = [0xff000000, 0xff00ff00, 0xff000000, 0xffff0000];
        let picture = Picture::new(2, 2, &pixels);
        let mut palette = [0u32; MAX_PALETTE_SIZE];

        let num_colors = get_color_palette(&picture.pic, palette.as_mut_ptr());
        verify_that!(num_colors, eq(3))?;
        verify_that!(&palette[0..3], eq(&[0xff000000, 0xff00ff00, 0xffff0000]))?;
        Ok(())
    }

    #[gtest]
    fn test_get_color_palette_null_palette() -> Result<()> {
        let pixels = [0xff000000, 0xff00ff00, 0xff000000, 0xffff0000];
        let picture = Picture::new(2, 2, &pixels);

        let num_colors = get_color_palette(&picture.pic, ptr::null_mut());
        verify_that!(num_colors, eq(3))?;
        Ok(())
    }

    #[gtest]
    fn test_get_color_palette_too_many_colors() -> Result<()> {
        let pixels: Vec<u32> = (0..=(MAX_PALETTE_SIZE as u32)).collect();
        let picture = Picture::new(MAX_PALETTE_SIZE as i32 + 1, 1, &pixels);

        let num_colors = get_color_palette(&picture.pic, ptr::null_mut());
        verify_that!(num_colors, eq(MAX_PALETTE_SIZE as i32 + 1))?;
        Ok(())
    }

    #[gtest]
    fn test_get_color_palette_max_palette_size() -> Result<()> {
        let pixels: Vec<u32> = (0..(MAX_PALETTE_SIZE as u32)).collect();
        let picture = Picture::new(MAX_PALETTE_SIZE as i32, 1, &pixels);
        let mut palette = [0u32; MAX_PALETTE_SIZE];

        let num_colors = get_color_palette(&picture.pic, palette.as_mut_ptr());
        verify_that!(num_colors, eq(MAX_PALETTE_SIZE as i32))?;
        let expected_palette: Vec<u32> = (0..MAX_PALETTE_SIZE as u32).collect();
        verify_that!(&palette[..], eq(&expected_palette[..]))?;
        Ok(())
    }

    #[gtest]
    fn test_get_color_palette_empty_picture() -> Result<()> {
        let mut picture = Picture::new(0, 0, &[]);
        // The C function get_color_palette crashes for 0x0 images because it
        // dereferences a null pic.argb. To avoid the crash while still testing
        // the empty picture case, we point argb to a dummy value. The loops in
        // get_color_palette depend on width and height, so they won't execute and
        // the function should return 0.
        let mut dummy_argb = [0u32];
        picture.pic.argb = dummy_argb.as_mut_ptr();

        let mut palette = [0u32; MAX_PALETTE_SIZE];
        let num_colors = get_color_palette(&picture.pic, palette.as_mut_ptr());
        verify_that!(num_colors, eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_search_color_no_idx() -> Result<()> {
        let sorted = [10, 20, 30, 40, 50];
        let num_colors = sorted.len() as i32;
        verify_that!(search_color_no_idx(sorted.as_ptr(), 10, num_colors), eq(0))?;
        verify_that!(search_color_no_idx(sorted.as_ptr(), 30, num_colors), eq(2))?;
        verify_that!(search_color_no_idx(sorted.as_ptr(), 50, num_colors), eq(4))?;

        let one_color = [42];
        verify_that!(search_color_no_idx(one_color.as_ptr(), 42, 1), eq(0))?;
        Ok(())
    }

    #[gtest]
    fn test_prepare_map_to_palette() -> Result<()> {
        let palette = [30, 10, 50, 20, 40];
        let num_colors = palette.len() as u32;
        let mut sorted = [0u32; 5];
        let mut idx_map = [0u32; 5];

        prepare_map_to_palette(
            palette.as_ptr(),
            num_colors,
            sorted.as_mut_ptr(),
            idx_map.as_mut_ptr(),
        );

        let expected_sorted = [10, 20, 30, 40, 50];
        let expected_idx_map = [1, 3, 0, 4, 2]; // sorted[0]=10=palette[1], sorted[1]=20=palette[3],
                                                // ...
        verify_that!(sorted, eq(expected_sorted))?;
        verify_that!(idx_map, eq(expected_idx_map))?;
        Ok(())
    }

    #[gtest]
    fn test_palette_sort_default() -> Result<()> {
        let palette_sorted = [1, 2, 3, 4, 5];
        let num_colors = palette_sorted.len() as u32;
        let mut palette = [0u32; 5];
        let result = palette_sort(
            PaletteSorting::SortedDefault,
            ptr::null(),
            palette_sorted.as_ptr(),
            num_colors,
            palette.as_mut_ptr(),
        );
        verify_that!(result, eq(1))?;
        verify_that!(palette, eq(palette_sorted))?;
        Ok(())
    }

    #[gtest]
    fn test_palette_sort_default_zero_gt17() -> Result<()> {
        let palette_sorted_zero: Vec<u32> = (0..20).collect();
        let num_colors_zero = palette_sorted_zero.len() as u32;
        let mut palette_zero = vec![0u32; 20];
        let result = palette_sort(
            PaletteSorting::SortedDefault,
            ptr::null(),
            palette_sorted_zero.as_ptr(),
            num_colors_zero,
            palette_zero.as_mut_ptr(),
        );
        verify_that!(result, eq(1))?;
        let mut expected_palette_zero: Vec<u32> = (1..20).collect();
        expected_palette_zero.push(0);
        verify_that!(&palette_zero, eq(&expected_palette_zero))?;
        Ok(())
    }

    #[gtest]
    fn test_palette_sort_default_zero_lte17() -> Result<()> {
        let palette_sorted_zero: Vec<u32> = (0..10).collect();
        let num_colors_zero = palette_sorted_zero.len() as u32;
        let mut palette_zero = vec![0u32; 10];
        let result = palette_sort(
            PaletteSorting::SortedDefault,
            ptr::null(),
            palette_sorted_zero.as_ptr(),
            num_colors_zero,
            palette_zero.as_mut_ptr(),
        );
        verify_that!(result, eq(1))?;
        verify_that!(&palette_zero, eq(&palette_sorted_zero))?;
        Ok(())
    }

    #[gtest]
    fn test_palette_sort_minimize_delta_monotonous() -> Result<()> {
        let palette_sorted = [0xff102030, 0xff203040, 0xff304050];
        let num_colors = palette_sorted.len() as u32;
        let mut palette = [0u32; 3];
        let result = palette_sort(
            PaletteSorting::MinimizeDelta,
            ptr::null(),
            palette_sorted.as_ptr(),
            num_colors,
            palette.as_mut_ptr(),
        );
        verify_that!(result, eq(1))?;
        verify_that!(palette, eq(palette_sorted))?;
        Ok(())
    }

    #[gtest]
    fn test_palette_sort_minimize_delta_non_monotonous() -> Result<()> {
        let palette_sorted = [0xff101010, 0xff808080, 0xff202020];
        let num_colors = palette_sorted.len() as u32;
        let mut palette = [0u32; 3];
        let result = palette_sort(
            PaletteSorting::MinimizeDelta,
            ptr::null(),
            palette_sorted.as_ptr(),
            num_colors,
            palette.as_mut_ptr(),
        );
        verify_that!(result, eq(1))?;
        // Greedy should pick 0xff101010, then 0xff202020, then 0xff808080
        let expected_palette = [0xff101010, 0xff202020, 0xff808080];
        verify_that!(palette, eq(expected_palette))?;
        Ok(())
    }

    #[gtest]
    fn test_palette_sort_modified_zeng() -> Result<()> {
        let pixels = [
            0xff0000ff, 0xff0000ff, 0xff00ff00, 0xff00ff00, 0xff0000ff, 0xff0000ff, 0xff00ff00,
            0xff00ff00, 0xffff0000, 0xffff0000, 0xff000000, 0xff000000, 0xffff0000, 0xffff0000,
            0xff000000, 0xff000000,
        ];
        let picture = Picture::new(4, 4, &pixels);

        let mut palette_sorted_buf = [0u32; MAX_PALETTE_SIZE];
        let num_colors = get_color_palette(&picture.pic, palette_sorted_buf.as_mut_ptr());
        assert_that!(num_colors, eq(4));
        let palette_sorted = &palette_sorted_buf[..num_colors as usize];

        let mut palette = [0u32; 4];
        let result = palette_sort(
            PaletteSorting::ModifiedZeng,
            &picture.pic,
            palette_sorted.as_ptr(),
            num_colors as u32,
            palette.as_mut_ptr(),
        );
        verify_that!(result, eq(1))?;
        let mut sorted_result = palette;
        sorted_result.sort();
        verify_that!(&sorted_result, eq(palette_sorted))?;
        verify_that!(&palette, not(eq(palette_sorted)))?;
        Ok(())
    }

    #[gtest]
    fn test_get_color_palette_hash_collision() -> Result<()> {
        // These two colors cause a hash collision in get_color_palette's hash table.
        let c1 = 0xff000001;
        let c2 = 0xff080000;
        let c3 = 0xff000002;
        let pixels = [c1, c2, c3];
        let picture = Picture::new(3, 1, &pixels);
        let mut palette = [0u32; MAX_PALETTE_SIZE];

        let num_colors = get_color_palette(&picture.pic, palette.as_mut_ptr());
        verify_that!(num_colors, eq(3))?;
        let mut found_palette = palette[0..3].to_vec();
        found_palette.sort();
        let mut expected_palette = [c1, c2, c3];
        expected_palette.sort();
        verify_that!(found_palette, eq(&expected_palette))?;
        Ok(())
    }
}
