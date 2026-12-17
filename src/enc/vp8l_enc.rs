// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! main entry for the lossless encoder.

use crate::dec::MAX_HUFF_IMAGE_SIZE;
use crate::dsp::{
    vp8l_fast_log2, vp8l_prefix_encode, vp8l_sub_pixels, vp8l_sub_sample_size, VP8LBundleColorMap,
    VP8LEncDspInit, VP8LSubtractGreenFromBlueAndRed, LOG_2_PRECISION_BITS,
};
use crate::enc::{
    pix_or_copy_cache_idx, pix_or_copy_distance, pix_or_copy_is_cache_idx, pix_or_copy_is_literal,
    pix_or_copy_length, pix_or_copy_literal, vp8_apply_near_lossless, vp8l_allocate_histogram,
    vp8l_allocate_histogram_set, vp8l_backward_refs_clear, vp8l_backward_refs_init,
    vp8l_bits_entropy, vp8l_color_space_transform, vp8l_free_histogram, vp8l_free_histogram_set,
    vp8l_get_backward_references, vp8l_get_histo_image_symbols, vp8l_hash_chain_clear,
    vp8l_hash_chain_fill, vp8l_hash_chain_init, vp8l_histogram_num_codes, vp8l_histogram_set_clear,
    vp8l_histogram_store_refs, vp8l_optimize_sampling, vp8l_refs_cursor_init,
    vp8l_refs_cursor_next, vp8l_refs_cursor_next_block, vp8l_refs_cursor_ok, vp8l_residual_image,
    webp_encoding_set_error, webp_report_progress, VP8LBackwardRefs, VP8LEncoder,
    VP8LEncoderARGBContent, VP8LHashChain, VP8LHistogram, VP8LHistogramSet, VP8LLZ77Type,
    VP8LRefsCursor, WebPPictureHasTransparency, WebPPictureView, MAX_COLOR_CACHE_BITS,
    MAX_REFS_BLOCK_PER_IMAGE, MAX_TRANSFORM_BITS,
};
use crate::utils::{
    get_color_palette, palette_sort, prepare_map_to_palette, put_le32, search_color_no_idx,
    try_vec_filled, vp8l_bit_writer_clone, vp8l_bit_writer_finish, vp8l_bit_writer_init,
    vp8l_bit_writer_num_bytes, vp8l_bit_writer_reset, vp8l_bit_writer_swap,
    vp8l_bit_writer_wipe_out, vp8l_create_compressed_huffman_tree, vp8l_create_huffman_tree,
    vp8l_put_bits, webp_align, webp_safe_calloc, webp_safe_free, webp_safe_malloc, BitsLog2Floor,
    HuffmanTree, HuffmanTreeCode, HuffmanTreeToken, PaletteSorting, VP8LBitWriter,
    WebPGetWorkerInterface, WebPWorker, WEBP_ALIGN_CST,
};
use crate::webp::encode::{
    webp_picture_init, WebPAuxStats, WebPConfig, WebPEncodingError, WebPImageHint, WebPPicture,
    WEBP_MAX_DIMENSION,
};
use crate::webp::format_constants::{
    VP8LImageTransformType, CHUNK_HEADER_SIZE, CODE_LENGTH_CODES, MAX_PALETTE_SIZE,
    MIN_HUFFMAN_BITS, MIN_TRANSFORM_BITS, NUM_DISTANCE_CODES, NUM_HUFFMAN_BITS, NUM_LENGTH_CODES,
    NUM_LITERAL_CODES, NUM_TRANSFORM_BITS, RIFF_HEADER_SIZE, TAG_SIZE, TRANSFORM_PRESENT,
    VP8L_IMAGE_SIZE_BITS, VP8L_MAGIC_BYTE, VP8L_SIGNATURE_SIZE, VP8L_VERSION, VP8L_VERSION_BITS,
};
use crate::webp::mux_types::WebPFeatureFlags;
use libc::{c_int, c_uint, c_void, memcpy, memset, size_t};
use std::mem::{size_of, size_of_val, MaybeUninit};
use std::ptr;

const MAX_HUFFMAN_BITS: c_int = MIN_HUFFMAN_BITS + (1 << NUM_HUFFMAN_BITS) - 1;
/// Empirical value for which it becomes too computationally expensive to
/// compute the best predictor image.
const MAX_PREDICTOR_IMAGE_SIZE: c_int = 1 << 14;

// -----------------------------------------------------------------------------
// Palette

/// These five modes are evaluated and their respective entropy is computed.
#[derive(Copy, Clone, PartialEq)]
enum EntropyIx {
    Direct = 0,
    Spatial = 1,
    SubGreen = 2,
    SpatialSubGreen = 3,
    Palette = 4,
    PaletteAndSpatial = 5,
    NumEntropyIx = 6,
}

impl TryFrom<u8> for EntropyIx {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Direct),
            1 => Ok(Self::Spatial),
            2 => Ok(Self::SubGreen),
            3 => Ok(Self::SpatialSubGreen),
            4 => Ok(Self::Palette),
            5 => Ok(Self::PaletteAndSpatial),
            6 => Ok(Self::NumEntropyIx),
            _ => Err(&"Invalid value for EntropyIx"),
        }
    }
}

#[derive(Copy, Clone, PartialEq)]
enum HistoIx {
    HistoAlpha = 0,
    HistoAlphaPred,
    HistoGreen,
    HistoGreenPred,
    HistoRed,
    HistoRedPred,
    HistoBlue,
    HistoBluePred,
    HistoRedSubGreen,
    HistoRedPredSubGreen,
    HistoBlueSubGreen,
    HistoBluePredSubGreen,
    HistoPalette,
    HistoTotal, // Must be last.
}

const NUM_BUCKETS: usize = 256;

type HistogramBuckets = [u32; NUM_BUCKETS];

/// Keeping track of histograms, indexed by HistoIx.
/// Ideally, this would just be a struct with meaningful fields, but the
/// calculation of `entropy_comp` uses the index. One refactoring at a time :)
struct Histograms {
    category: [HistogramBuckets; HistoIx::HistoTotal as usize],
}

fn add_single_sub_green(p: u32, r: &mut HistogramBuckets, b: &mut HistogramBuckets) {
    let green = (p as c_int) >> 8; // The upper bits are masked away later.
    r[((((p as c_int) >> 16) - green) & 0xff) as usize] += 1;
    b[((((p as c_int) >> 0) - green) & 0xff) as usize] += 1;
}

fn add_single(
    p: u32,
    a: &mut HistogramBuckets,
    r: &mut HistogramBuckets,
    g: &mut HistogramBuckets,
    b: &mut HistogramBuckets,
) {
    a[((p >> 24) & 0xff) as usize] += 1;
    r[((p >> 16) & 0xff) as usize] += 1;
    g[((p >> 8) & 0xff) as usize] += 1;
    b[((p >> 0) & 0xff) as usize] += 1;
}

#[inline(always)]
fn hash_pix(pix: u32) -> u8 {
    // Note that masking with 0xffffffffu is for preventing an
    // 'unsigned int overflow' warning. Doesn't impact the compiled code.
    ((((pix as u64 + (pix as u64 >> 19)) * 0x39c5fba7u64) & 0xffffffffu64) >> 24) as u8
}

/// Sets *red_and_blue_always_zero to 1 if the red and blue components are always
/// zero in the input image.
/// Sets *red_and_blue_transformed_always_zero to 1 if the red and blue
/// components are always zero after applying the best transform
/// (*min_entropy_ix).
///
/// # Safety
///
/// When `!(use_palette && palette_size <= 16)`, `argb` must point to `height`
/// rows of at least `width` readable `u32`s spaced `argb_stride` apart (and
/// `argb[0]` must be valid). When `use_palette && palette_size <= 16`,
/// `palette_sorted` must contain at least `palette_size` entries.
#[must_use]
unsafe fn analyze_entropy(
    argb: *const u32,
    width: c_int,
    height: c_int,
    argb_stride: c_int,
    use_palette: bool,
    palette_size: c_int,
    palette_sorted: &[u32],
    transform_bits: c_int,
    min_entropy_ix: &mut EntropyIx,
    red_and_blue_always_zero: &mut c_int,
    red_and_blue_transformed_always_zero: &mut c_int,
) -> bool {
    if use_palette && palette_size <= 16 {
        // In the case of small palettes, we pack 2, 4 or 8 pixels together. In
        // practice, small palettes are better than any other transform.
        *min_entropy_ix = EntropyIx::Palette;
        *red_and_blue_always_zero = 1;
        for i in 0..palette_size {
            if (palette_sorted[i as usize] & 0x00ff00ff) != 0 {
                *red_and_blue_always_zero = 0;
                break;
            }
        }
        *red_and_blue_transformed_always_zero = 1;
        return true;
    }

    let histo = webp_safe_calloc(1, size_of::<Histograms>()) as *mut Histograms;
    if histo.is_null() {
        return false;
    }
    unsafe {
        {
            let mut prev_row: *const u32 = ptr::null();
            let mut curr_row = argb;
            let mut pix_prev = *argb.offset(0); // Skip the first pixel.
            for _ in 0..height {
                for x in 0..width {
                    let pix = *curr_row.offset(x as isize);
                    let pix_diff = vp8l_sub_pixels(pix, pix_prev);
                    pix_prev = pix;
                    if (pix_diff == 0)
                        || (!prev_row.is_null() && pix == *prev_row.offset(x as isize))
                    {
                        continue;
                    }
                    add_single(
                        pix,
                        &mut (*histo).category[HistoIx::HistoAlpha as usize],
                        &mut (*histo).category[HistoIx::HistoRed as usize],
                        &mut (*histo).category[HistoIx::HistoGreen as usize],
                        &mut (*histo).category[HistoIx::HistoBlue as usize],
                    );
                    add_single(
                        pix_diff,
                        &mut (*histo).category[HistoIx::HistoAlphaPred as usize],
                        &mut (*histo).category[HistoIx::HistoRedPred as usize],
                        &mut (*histo).category[HistoIx::HistoGreenPred as usize],
                        &mut (*histo).category[HistoIx::HistoBluePred as usize],
                    );
                    add_single_sub_green(
                        pix,
                        &mut (*histo).category[HistoIx::HistoRedSubGreen as usize],
                        &mut (*histo).category[HistoIx::HistoBlueSubGreen as usize],
                    );
                    add_single_sub_green(
                        pix_diff,
                        &mut (*histo).category[HistoIx::HistoRedPredSubGreen as usize],
                        &mut (*histo).category[HistoIx::HistoBluePredSubGreen as usize],
                    );
                    {
                        // Approximate the palette by the entropy of the multiplicative hash.
                        let hash = hash_pix(pix);
                        (*histo).category[HistoIx::HistoPalette as usize][hash as usize] += 1;
                    }
                }
                prev_row = curr_row;
                curr_row = curr_row.offset(argb_stride as isize);
            }
        }
        {
            let mut entropy_comp = [0u64; HistoIx::HistoTotal as usize];
            let mut entropy = [0u64; EntropyIx::NumEntropyIx as usize];
            let last_mode_to_analyze =
                if use_palette { EntropyIx::Palette } else { EntropyIx::SpatialSubGreen };

            // Let's add one zero to the predicted histograms. The zeros are removed
            // too efficiently by the pix_diff == 0 comparison, at least one of the
            // zeros is likely to exist.
            (*histo).category[HistoIx::HistoRedPredSubGreen as usize][0] += 1;
            (*histo).category[HistoIx::HistoBluePredSubGreen as usize][0] += 1;
            (*histo).category[HistoIx::HistoRedPred as usize][0] += 1;
            (*histo).category[HistoIx::HistoGreenPred as usize][0] += 1;
            (*histo).category[HistoIx::HistoBluePred as usize][0] += 1;
            (*histo).category[HistoIx::HistoAlphaPred as usize][0] += 1;

            for i in 0..HistoIx::HistoTotal as usize {
                entropy_comp[i] =
                    vp8l_bits_entropy((*histo).category[i].as_ptr(), NUM_BUCKETS as c_int) as u64;
            }
            entropy[EntropyIx::Direct as usize] = entropy_comp[HistoIx::HistoAlpha as usize]
                + entropy_comp[HistoIx::HistoRed as usize]
                + entropy_comp[HistoIx::HistoGreen as usize]
                + entropy_comp[HistoIx::HistoBlue as usize];
            entropy[EntropyIx::Spatial as usize] = entropy_comp[HistoIx::HistoAlphaPred as usize]
                + entropy_comp[HistoIx::HistoRedPred as usize]
                + entropy_comp[HistoIx::HistoGreenPred as usize]
                + entropy_comp[HistoIx::HistoBluePred as usize];
            entropy[EntropyIx::SubGreen as usize] = entropy_comp[HistoIx::HistoAlpha as usize]
                + entropy_comp[HistoIx::HistoRedSubGreen as usize]
                + entropy_comp[HistoIx::HistoGreen as usize]
                + entropy_comp[HistoIx::HistoBlueSubGreen as usize];
            entropy[EntropyIx::SpatialSubGreen as usize] = entropy_comp
                [HistoIx::HistoAlphaPred as usize]
                + entropy_comp[HistoIx::HistoRedPredSubGreen as usize]
                + entropy_comp[HistoIx::HistoGreenPred as usize]
                + entropy_comp[HistoIx::HistoBluePredSubGreen as usize];
            entropy[EntropyIx::Palette as usize] = entropy_comp[HistoIx::HistoPalette as usize];

            // When including transforms, there is an overhead in bits from
            // storing them. This overhead is small but matters for small images.
            // For spatial, there are 14 transformations.
            entropy[EntropyIx::Spatial as usize] +=
                vp8l_sub_sample_size(width as u32, transform_bits as u32) as u64
                    * vp8l_sub_sample_size(height as u32, transform_bits as u32) as u64
                    * vp8l_fast_log2(14) as u64;
            // For color transforms: 24 as only 3 channels are considered in a
            // ColorTransformElement.
            entropy[EntropyIx::SpatialSubGreen as usize] +=
                vp8l_sub_sample_size(width as u32, transform_bits as u32) as u64
                    * vp8l_sub_sample_size(height as u32, transform_bits as u32) as u64
                    * vp8l_fast_log2(24) as u64;
            // For palettes, add the cost of storing the palette.
            // We empirically estimate the cost of a compressed entry as 8 bits.
            // The palette is differential-coded when compressed hence a much
            // lower cost than sizeof(uint32_t)*8.
            entropy[EntropyIx::Palette as usize] +=
                (palette_size as u64 * 8) << LOG_2_PRECISION_BITS;

            *min_entropy_ix = EntropyIx::Direct;
            for i in (EntropyIx::Direct as u8 + 1)..=(last_mode_to_analyze as u8) {
                if entropy[*min_entropy_ix as usize] > entropy[i as usize] {
                    *min_entropy_ix = EntropyIx::try_from(i).expect("Invalid entropy index");
                }
            }
            debug_assert!(*min_entropy_ix as c_int <= last_mode_to_analyze as c_int);
        }
        // Every skipped pixel above equals an earlier pixel (pix_prev or
        // prev_row[x]), so argb[0] together with kHistoRed and kHistoBlue cover
        // all distinct colors in the image.
        *red_and_blue_always_zero = ((*argb.offset(0) & 0x00ff00ff) == 0) as c_int;
        let mut i = 1;
        while *red_and_blue_always_zero != 0 && i < NUM_BUCKETS {
            if ((*histo).category[HistoIx::HistoRed as usize][i]
                | (*histo).category[HistoIx::HistoBlue as usize][i])
                != 0
            {
                *red_and_blue_always_zero = 0;
                break;
            }
            i += 1;
        }
        // Let's check if the histogram of the chosen entropy mode has
        // non-zero red and blue values. If all are zero, we can later skip
        // the cross color optimization.
        {
            const HISTO_PAIRS: [[HistoIx; 2]; 5] = [
                [HistoIx::HistoRed, HistoIx::HistoBlue],
                [HistoIx::HistoRedPred, HistoIx::HistoBluePred],
                [HistoIx::HistoRedSubGreen, HistoIx::HistoBlueSubGreen],
                [HistoIx::HistoRedPredSubGreen, HistoIx::HistoBluePredSubGreen],
                [HistoIx::HistoRed, HistoIx::HistoBlue],
            ];
            let red_histo = &(*histo).category[HISTO_PAIRS[*min_entropy_ix as usize][0] as usize];
            let blue_histo = &(*histo).category[HISTO_PAIRS[*min_entropy_ix as usize][1] as usize];
            *red_and_blue_transformed_always_zero = 1;
            for i in 1..NUM_BUCKETS {
                if (red_histo[i] | blue_histo[i]) != 0 {
                    *red_and_blue_transformed_always_zero = 0;
                    break;
                }
            }
        }
        webp_safe_free(histo as *mut c_void);
    }
    true
}

/// Clamp histogram and transform bits.
fn clamp_bits(
    width: c_int,
    height: c_int,
    mut bits: c_int,
    min_bits: c_int,
    max_bits: c_int,
    image_size_max: c_int,
) -> c_int {
    bits = bits.clamp(min_bits, max_bits);
    let mut image_size = vp8l_sub_sample_size(width as u32, bits as u32)
        * vp8l_sub_sample_size(height as u32, bits as u32);
    while bits < max_bits && image_size > image_size_max as u32 {
        bits += 1;
        image_size = vp8l_sub_sample_size(width as u32, bits as u32)
            * vp8l_sub_sample_size(height as u32, bits as u32);
    }
    // In case the bits reduce the image too much, choose the smallest value
    // setting the histogram image size to 1.
    while bits > min_bits && image_size == 1 {
        image_size = vp8l_sub_sample_size(width as u32, (bits - 1) as u32)
            * vp8l_sub_sample_size(height as u32, (bits - 1) as u32);
        if image_size != 1 {
            break;
        }
        bits -= 1;
    }
    bits
}

fn get_histo_bits(method: c_int, use_palette: bool, width: c_int, height: c_int) -> c_int {
    // Make tile size a function of encoding method (Range: 0 to 6).
    let histo_bits = (if use_palette { 9 } else { 7 }) - method;
    clamp_bits(
        width,
        height,
        histo_bits,
        MIN_HUFFMAN_BITS,
        MAX_HUFFMAN_BITS,
        MAX_HUFF_IMAGE_SIZE as c_int,
    )
}

fn get_transform_bits(method: c_int, histo_bits: c_int) -> c_int {
    let max_transform_bits = if method < 4 {
        6
    } else if method > 4 {
        4
    } else {
        5
    };
    let res = if histo_bits > max_transform_bits { max_transform_bits } else { histo_bits };
    debug_assert!(res <= MAX_TRANSFORM_BITS as c_int);
    res
}

/// Set of parameters to be used in each iteration of the cruncher.
const CRUNCH_SUBCONFIGS_MAX: usize = 2;

#[derive(Clone, Default)]
struct CrunchSubConfig {
    lz77: c_int,
    do_no_cache: bool,
}

#[derive(Clone, Default)]
struct CrunchConfig {
    entropy_idx: c_int,
    palette_sorting_type: PaletteSorting,
    sub_configs: [CrunchSubConfig; CRUNCH_SUBCONFIGS_MAX],
    sub_configs_size: c_int,
}

/// +2 because we add a palette sorting configuration for kPalette and
/// kPaletteAndSpatial.
const CRUNCH_CONFIGS_MAX: usize =
    (EntropyIx::NumEntropyIx as usize) + 2 * PaletteSorting::PaletteSortingNum as usize;

/// Palette size above which the spatial-sort trial pays off for itself,
/// regardless of AnalyzeEntropy()'s guess.
const MIN_PALETTE_SIZE_FOR_SPATIAL_SORT: c_int = 225;

/// Appends one crunch_config per PaletteSorting method compatible with
/// entropy_idx.
/// * MinLA refinements: kPaletteAndSpatial only (they need a predictor).
/// * kModifiedZeng: optional (win is small, <~3% of images). Reserved for -z 9.
fn add_palette_sorting_configs(
    entropy_idx: EntropyIx,
    include_modified_zeng: bool,
    crunch_configs: &mut [CrunchConfig; CRUNCH_CONFIGS_MAX],
    crunch_configs_size: &mut c_int,
) {
    for sorting_method in 0..(PaletteSorting::PaletteSortingNum as u8) {
        let typed_sorting_method =
            PaletteSorting::try_from(sorting_method).expect("Invalid PaletteSorting index");
        // TODO(vrabaud) kSortedDefault should be tested. It is omitted for now
        // for backward compatibility.
        if typed_sorting_method == PaletteSorting::UnusedPalette
            || typed_sorting_method == PaletteSorting::SortedDefault
        {
            continue;
        }
        if typed_sorting_method == PaletteSorting::ModifiedZeng && !include_modified_zeng {
            continue;
        }
        if (typed_sorting_method == PaletteSorting::MinLAFromZeng
            || typed_sorting_method == PaletteSorting::MinLAFromDelta)
            && entropy_idx != EntropyIx::PaletteAndSpatial
        {
            continue;
        }
        debug_assert!((*crunch_configs_size as usize) < CRUNCH_CONFIGS_MAX);
        crunch_configs[*crunch_configs_size as usize].entropy_idx = entropy_idx as c_int;
        crunch_configs[*crunch_configs_size as usize].palette_sorting_type = typed_sorting_method;
        *crunch_configs_size += 1;
    }
}

#[must_use]
fn encoder_analyze(
    enc: &mut VP8LEncoder,
    crunch_configs: &mut [CrunchConfig; CRUNCH_CONFIGS_MAX],
    crunch_configs_size: &mut c_int,
    red_and_blue_transformed_always_zero: &mut c_int,
) -> bool {
    let pic = unsafe { &*enc.pic };
    let width = pic.width;
    let height = pic.height;
    let config = unsafe { &*enc.config };
    let method = config.method;
    let low_effort = config.method == 0;
    // If set to 0, analyze the cache with the computed cache value. If 1, also
    // analyze with no-cache.
    let mut do_no_cache = false;
    debug_assert!(!pic.argb.is_null());

    // Check whether a palette is possible.
    enc.palette_size = get_color_palette(pic, enc.palette_sorted.as_mut_ptr());
    let use_palette = enc.palette_size <= MAX_PALETTE_SIZE as c_int;
    if !use_palette {
        enc.palette_size = 0;
    }

    // Empirical bit sizes.
    enc.histo_bits = get_histo_bits(method, use_palette, pic.width, pic.height);
    let transform_bits = get_transform_bits(method, enc.histo_bits);
    enc.predictor_transform_bits = transform_bits;
    enc.cross_color_transform_bits = transform_bits;

    if low_effort {
        // AnalyzeEntropy is somewhat slow.
        crunch_configs[0].entropy_idx = if use_palette {
            EntropyIx::Palette as c_int
        } else {
            EntropyIx::SpatialSubGreen as c_int
        };
        crunch_configs[0].palette_sorting_type =
            if use_palette { PaletteSorting::SortedDefault } else { PaletteSorting::UnusedPalette };
        *crunch_configs_size = 1;
    } else {
        let mut min_entropy_ix = EntropyIx::Direct;
        let mut red_and_blue_always_zero = 0;
        if !unsafe {
            analyze_entropy(
                pic.argb,
                width,
                height,
                pic.argb_stride,
                use_palette,
                enc.palette_size,
                &enc.palette_sorted,
                transform_bits,
                &mut min_entropy_ix,
                &mut red_and_blue_always_zero,
                red_and_blue_transformed_always_zero,
            )
        } {
            return false;
        }
        if method == 6 && config.quality == 100.0 {
            do_no_cache = true;
            // Go brute force on all transforms.
            *crunch_configs_size = 0;
            for i in 0..EntropyIx::NumEntropyIx as c_int {
                // Subtracting green when red and blue are already always 0 only
                // duplicates the negated green channel into red and blue.
                if (i == EntropyIx::SubGreen as c_int || i == EntropyIx::SpatialSubGreen as c_int)
                    && red_and_blue_always_zero != 0
                {
                    continue;
                }
                // We can only apply kPalette or kPaletteAndSpatial if we can indeed use
                // a palette.
                if (i != EntropyIx::Palette as c_int && i != EntropyIx::PaletteAndSpatial as c_int)
                    || use_palette
                {
                    debug_assert!((*crunch_configs_size as usize) < CRUNCH_CONFIGS_MAX);
                    if use_palette
                        && (i == EntropyIx::Palette as c_int
                            || i == EntropyIx::PaletteAndSpatial as c_int)
                    {
                        add_palette_sorting_configs(
                            EntropyIx::try_from(i as u8).expect("Invalid EntropyIx"),
                            /* include_modified_zeng= */ true,
                            crunch_configs,
                            crunch_configs_size,
                        );
                    } else {
                        crunch_configs[*crunch_configs_size as usize].entropy_idx = i;
                        crunch_configs[*crunch_configs_size as usize].palette_sorting_type =
                            PaletteSorting::UnusedPalette;
                        *crunch_configs_size += 1;
                    }
                }
            }
        } else {
            // Only choose the guessed best transform.
            *crunch_configs_size = 1;
            crunch_configs[0].entropy_idx = min_entropy_ix as c_int;
            crunch_configs[0].palette_sorting_type = if use_palette {
                PaletteSorting::MinimizeDelta
            } else {
                PaletteSorting::UnusedPalette
            };
            if method >= 4 && config.quality >= 50.0 {
                if method == 5 {
                    // Test with and without color cache.
                    do_no_cache = true;
                }
                if use_palette
                    && (min_entropy_ix == EntropyIx::Palette
                        || enc.palette_size >= MIN_PALETTE_SIZE_FOR_SPATIAL_SORT)
                {
                    add_palette_sorting_configs(
                        EntropyIx::PaletteAndSpatial,
                        /* include_modified_zeng= */ false,
                        crunch_configs,
                        crunch_configs_size,
                    );
                }
            }
        }
    }
    // Fill in the different LZ77s.
    // Try out multiple LZ77 on images with few colors.
    let n_lz77s = if !low_effort && enc.palette_size > 0 && enc.palette_size <= 16 { 2 } else { 1 };
    debug_assert!(n_lz77s as usize <= CRUNCH_SUBCONFIGS_MAX);
    for i in 0..*crunch_configs_size {
        for j in 0..n_lz77s {
            debug_assert!(j < CRUNCH_SUBCONFIGS_MAX as c_int);
            crunch_configs[i as usize].sub_configs[j as usize].lz77 = if j == 0 {
                (VP8LLZ77Type::LZ77Standard as c_int) | (VP8LLZ77Type::LZ77RLE as c_int)
            } else {
                VP8LLZ77Type::LZ77Box as c_int
            };
            crunch_configs[i as usize].sub_configs[j as usize].do_no_cache = do_no_cache;
        }
        crunch_configs[i as usize].sub_configs_size = n_lz77s;
    }
    true
}

#[must_use]
fn encoder_init(enc: &mut VP8LEncoder) -> bool {
    let pic = unsafe { &*enc.pic };
    let width = pic.width;
    let height = pic.height;
    let pix_cnt = width * height;
    // we round the block size up, so we're guaranteed to have
    // at most MAX_REFS_BLOCK_PER_IMAGE blocks used:
    let refs_block_size = (pix_cnt - 1) / MAX_REFS_BLOCK_PER_IMAGE + 1;
    unsafe {
        if vp8l_hash_chain_init(&mut enc.hash_chain, pix_cnt) == 0 {
            return false;
        }
        for i in 0..4 {
            vp8l_backward_refs_init(&mut enc.refs[i], refs_block_size);
        }
    }
    true
}

/// Returns false in case of memory error.
#[must_use]
fn get_huff_bit_lengths_and_codes(
    histogram_image: &VP8LHistogramSet,
    huffman_codes: &mut [HuffmanTreeCode],
) -> bool {
    let mut ok = false;
    let mut total_length_size = 0;
    let mut mem_buf = ptr::null_mut();
    let histogram_image_size = histogram_image.size as usize;
    let mut max_num_symbols = 0;
    let mut buf_rle = ptr::null_mut();
    let mut huff_tree = ptr::null_mut();

    // Iterate over all histograms and get the aggregate number of codes used.
    for i in 0..histogram_image_size {
        let histo = unsafe { *histogram_image.histograms.add(i) };
        let codes = &mut huffman_codes[(5 * i)..];
        debug_assert!(!histo.is_null());
        for k in 0..5 {
            let num_symbols = match k {
                0 => vp8l_histogram_num_codes(unsafe { (*histo).palette_code_bits }),
                4 => NUM_DISTANCE_CODES as c_int,
                _ => 256,
            };
            codes[k].num_symbols = num_symbols;
            total_length_size += num_symbols;
        }
    }

    // Allocate and Set Huffman codes.
    {
        mem_buf = webp_safe_calloc(total_length_size as u64, size_of::<u8>() + size_of::<u16>())
            as *mut u8;
        if mem_buf.is_null() {
            return goto_end(huff_tree, buf_rle, mem_buf, ok, huffman_codes, histogram_image_size);
        }

        let mut codes = mem_buf as *mut u16;
        let mut lengths = unsafe { codes.add(total_length_size as usize) as *mut u8 };

        for i in 0..(5 * histogram_image_size) {
            let bit_length = huffman_codes[i].num_symbols;
            huffman_codes[i].codes = codes;
            huffman_codes[i].code_lengths = lengths;
            codes = unsafe { codes.offset(bit_length as isize) };
            lengths = unsafe { lengths.offset(bit_length as isize) };
            if max_num_symbols < bit_length {
                max_num_symbols = bit_length;
            }
        }
    }

    let buf_rle = webp_safe_malloc(1, max_num_symbols as size_t) as *mut u8;
    let huff_tree =
        webp_safe_malloc(3 * max_num_symbols as u64, size_of::<HuffmanTree>()) as *mut HuffmanTree;
    if buf_rle.is_null() || huff_tree.is_null() {
        return goto_end(huff_tree, buf_rle, mem_buf, ok, huffman_codes, histogram_image_size);
    }

    // Create Huffman trees.
    for i in 0..histogram_image_size {
        let codes = &mut huffman_codes[(5 * i)..];
        let histo = unsafe { *histogram_image.histograms.offset(i as isize) };
        unsafe {
            vp8l_create_huffman_tree((*histo).literal, 15, buf_rle, huff_tree, &mut codes[0]);
            vp8l_create_huffman_tree(
                (*histo).red.as_mut_ptr(),
                15,
                buf_rle,
                huff_tree,
                &mut codes[1],
            );
            vp8l_create_huffman_tree(
                (*histo).blue.as_mut_ptr(),
                15,
                buf_rle,
                huff_tree,
                &mut codes[2],
            );
            vp8l_create_huffman_tree(
                (*histo).alpha.as_mut_ptr(),
                15,
                buf_rle,
                huff_tree,
                &mut codes[3],
            );
            vp8l_create_huffman_tree(
                (*histo).distance.as_mut_ptr(),
                15,
                buf_rle,
                huff_tree,
                &mut codes[4],
            );
        }
    }

    ok = true;
    fn goto_end(
        huff_tree: *mut HuffmanTree,
        buf_rle: *mut u8,
        mem_buf: *mut u8,
        ok: bool,
        huffman_codes: &mut [HuffmanTreeCode],
        histogram_image_size: usize,
    ) -> bool {
        webp_safe_free(huff_tree.cast());
        webp_safe_free(buf_rle.cast());
        if !ok {
            webp_safe_free(mem_buf.cast());
            unsafe {
                memset(
                    huffman_codes.as_mut_ptr().cast(),
                    0,
                    5 * histogram_image_size * size_of::<HuffmanTreeCode>(),
                );
            }
        }
        ok
    }

    goto_end(huff_tree, buf_rle, mem_buf, ok, huffman_codes, histogram_image_size)
}

fn store_huffman_tree_of_huffman_tree_to_bit_mask(
    bw: &mut VP8LBitWriter,
    code_length_bitdepth: &[u8],
) {
    // RFC 1951 will calm you down if you are worried about this funny sequence.
    // This sequence is tuned from that, but more weighted for lower symbol count,
    // and more spiking histograms.
    const STORAGE_ORDER: [u8; CODE_LENGTH_CODES] =
        [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // Throw away trailing zeros:
    let mut codes_to_store = CODE_LENGTH_CODES;
    while codes_to_store > 4 {
        if code_length_bitdepth[STORAGE_ORDER[codes_to_store - 1] as usize] != 0 {
            break;
        }
        codes_to_store -= 1;
    }
    unsafe {
        vp8l_put_bits(bw, (codes_to_store - 4) as u32, 4);
        for i in 0..codes_to_store {
            vp8l_put_bits(bw, code_length_bitdepth[STORAGE_ORDER[i] as usize] as u32, 3);
        }
    }
}

fn clear_huffman_tree_if_only_one_symbol(huffman_code: &mut HuffmanTreeCode) {
    let mut count = 0;
    for k in 0..huffman_code.num_symbols {
        if unsafe { *huffman_code.code_lengths.offset(k as isize) } != 0 {
            count += 1;
            if count > 1 {
                return;
            }
        }
    }
    for k in 0..huffman_code.num_symbols {
        unsafe {
            *huffman_code.code_lengths.offset(k as isize) = 0;
            *huffman_code.codes.offset(k as isize) = 0;
        }
    }
}

/// # Safety
///
/// The caller must ensure that, for the duration of the call, `bw`'s internal buffer pointers
/// satisfy `bw.buf <= bw.cur <= bw.end` within a single live writable allocation created by
/// `webp_safe_malloc`, `bw.cur` is aligned for `Vp8lWtype` whenever a flush can occur, and
/// `bw.used >= 0`.
unsafe fn store_huffman_tree_to_bit_mask(
    bw: &mut VP8LBitWriter,
    tokens: &[HuffmanTreeToken],
    codes: &[u16; CODE_LENGTH_CODES],
    code_lengths: &[u8; CODE_LENGTH_CODES],
) {
    for token in tokens {
        let ix = token.code as usize;
        let extra_bits = token.extra_bits as u32;
        // SAFETY: `bw: &mut VP8LBitWriter` is non-null, aligned, and exclusively accessible, and
        // its internal buffer/cursor/`used` invariants hold per `# Safety`. Each `vp8l_put_bits`
        // call preserves those invariants for the subsequent call and loop iterations.
        unsafe {
            vp8l_put_bits(bw, codes[ix] as u32, code_lengths[ix] as c_int);
            match ix {
                16 => vp8l_put_bits(bw, extra_bits, 2),
                17 => vp8l_put_bits(bw, extra_bits, 3),
                18 => vp8l_put_bits(bw, extra_bits, 7),
                _ => {}
            }
        }
    }
}

/// 'huff_tree' and 'tokens' are pre-alloacated buffers.
///
/// # Safety
///
/// The caller must ensure that, for the duration of the call:
/// - `bw` satisfies `store_huffman_tree_to_bit_mask`'s `# Safety` invariants.
/// - `huff_tree` is non-null and valid for reads/writes by `vp8l_create_huffman_tree`.
/// - `tree.num_symbols >= 0` with `(tree.num_symbols as usize) * size_of::<HuffmanTreeToken>()
///   <= isize::MAX as usize`, and `tree.code_lengths` is valid for reads of `tree.num_symbols`
///   initialized `u8` entries.
/// - `tokens` is non-null, aligned for `HuffmanTreeToken`, valid for reads and writes of
///   `tree.num_symbols` `HuffmanTreeToken` entries within a single live allocation, disjoint
///   from `bw`, `huff_tree`, and `tree`, and not mutated through any alias.
unsafe fn store_full_huffman_code(
    bw: &mut VP8LBitWriter,
    huff_tree: *mut HuffmanTree,
    tokens: *mut HuffmanTreeToken,
    tree: &HuffmanTreeCode,
) {
    let mut code_length_bitdepth = [0u8; CODE_LENGTH_CODES];
    let mut code_length_bitdepth_symbols = [0u16; CODE_LENGTH_CODES];
    let max_tokens = tree.num_symbols;
    let mut huffman_code = HuffmanTreeCode {
        num_symbols: CODE_LENGTH_CODES as c_int,
        code_lengths: code_length_bitdepth.as_mut_ptr(),
        codes: code_length_bitdepth_symbols.as_mut_ptr(),
    };

    unsafe { vp8l_put_bits(bw, 0, 1) };
    let num_tokens = vp8l_create_compressed_huffman_tree(tree, tokens, max_tokens);
    {
        let mut histogram = [0u32; CODE_LENGTH_CODES];
        let mut buf_rle = [0u8; CODE_LENGTH_CODES];
        for i in 0..num_tokens {
            unsafe {
                histogram[(*tokens.offset(i as isize)).code as usize] += 1;
            }
        }

        vp8l_create_huffman_tree(
            histogram.as_ptr() as *mut u32,
            7,
            buf_rle.as_mut_ptr(),
            huff_tree,
            &mut huffman_code,
        );
    }

    store_huffman_tree_of_huffman_tree_to_bit_mask(bw, &code_length_bitdepth);
    clear_huffman_tree_if_only_one_symbol(&mut huffman_code);
    {
        let mut trailing_zero_bits = 0;
        let mut trimmed_length = num_tokens;
        let mut i = num_tokens;
        while i > 0 {
            i -= 1;
            let ix = unsafe { (*tokens.offset(i as isize)).code as usize };
            if ix == 0 || ix == 17 || ix == 18 {
                trimmed_length -= 1; // discount trailing zeros
                trailing_zero_bits += code_length_bitdepth[ix] as c_int;
                if ix == 17 {
                    trailing_zero_bits += 3;
                } else if ix == 18 {
                    trailing_zero_bits += 7;
                }
            } else {
                break;
            }
        }
        let write_trimmed_length = trimmed_length > 1 && trailing_zero_bits > 12;
        let length = if write_trimmed_length { trimmed_length } else { num_tokens };
        unsafe {
            vp8l_put_bits(bw, write_trimmed_length as u32, 1);
            if write_trimmed_length {
                if trimmed_length == 2 {
                    vp8l_put_bits(bw, 0, 3 + 2); // nbitpairs=1, trimmed_length=2
                } else {
                    let nbits = BitsLog2Floor((trimmed_length - 2) as u32);
                    let nbitpairs = nbits / 2 + 1;
                    debug_assert!(trimmed_length > 2);
                    debug_assert!(nbitpairs - 1 < 8);
                    vp8l_put_bits(bw, (nbitpairs - 1) as u32, 3);
                    vp8l_put_bits(bw, (trimmed_length - 2) as u32, nbitpairs * 2);
                }
            }
        }
        if length > 0 {
            // SAFETY:
            // - `std::slice::from_raw_parts`: `length > 0` ensures non-negative `length as usize`,
            //   and `vp8l_create_compressed_huffman_tree` wrote `num_tokens <= max_tokens`
            //   (`tree.num_symbols`) initialized `HuffmanTreeToken` entries into `tokens` (with
            //   `length <= num_tokens`). By `# Safety`, `tokens` is non-null, aligned, readable
            //   within a single live allocation of `<= isize::MAX` bytes, and unmutated while
            //   `token_slice` is borrowed (the borrow ends when `store_huffman_tree_to_bit_mask`
            //   returns).
            // - `store_huffman_tree_to_bit_mask`: `bw` satisfies its `# Safety` invariants from
            //   this function's `# Safety` contract, preserved by the earlier `vp8l_put_bits`
            //   calls in this function.
            unsafe {
                let token_slice = std::slice::from_raw_parts(tokens, length as usize);
                store_huffman_tree_to_bit_mask(
                    bw,
                    token_slice,
                    &code_length_bitdepth_symbols,
                    &code_length_bitdepth,
                );
            }
        }
    }
}

/// 'huff_tree' and 'tokens' are pre-alloacted buffers.
fn store_huffman_code(
    bw: &mut VP8LBitWriter,
    huff_tree: *mut HuffmanTree,
    tokens: *mut HuffmanTreeToken,
    huffman_code: &HuffmanTreeCode,
) {
    let mut count = 0;
    let mut symbols = [0; 2];
    const MAX_BITS: c_int = 8;
    const MAX_SYMBOL: c_int = 1 << MAX_BITS;

    // Check whether it's a small tree.
    for i in 0..huffman_code.num_symbols {
        if count >= 3 {
            break;
        }
        if unsafe { *huffman_code.code_lengths.offset(i as isize) } != 0 {
            if count < 2 {
                symbols[count] = i;
            }
            count += 1;
        }
    }

    unsafe {
        if count == 0 {
            // emit minimal tree for empty cases
            // bits: small tree marker: 1, count-1: 0, large 8-bit code: 0, code: 0
            vp8l_put_bits(bw, 0x01, 4);
        } else if count <= 2 && symbols[0] < MAX_SYMBOL && symbols[1] < MAX_SYMBOL {
            vp8l_put_bits(bw, 1, 1); // Small tree marker to encode 1 or 2 symbols.
            vp8l_put_bits(bw, (count - 1) as u32, 1);
            if symbols[0] <= 1 {
                vp8l_put_bits(bw, 0, 1); // Code bit for small (1 bit) symbol value.
                vp8l_put_bits(bw, symbols[0] as u32, 1);
            } else {
                vp8l_put_bits(bw, 1, 1);
                vp8l_put_bits(bw, symbols[0] as u32, 8);
            }
            if count == 2 {
                vp8l_put_bits(bw, symbols[1] as u32, 8);
            }
        } else {
            store_full_huffman_code(bw, huff_tree, tokens, huffman_code);
        }
    }
}

#[inline(always)]
fn write_huffman_code(bw: &mut VP8LBitWriter, code: &HuffmanTreeCode, code_index: c_int) {
    let depth = unsafe { *code.code_lengths.offset(code_index as isize) };
    let symbol = unsafe { *code.codes.offset(code_index as isize) };
    unsafe { vp8l_put_bits(bw, symbol as u32, depth as c_int) };
}

#[inline(always)]
fn write_huffman_code_with_extra_bits(
    bw: &mut VP8LBitWriter,
    code: &HuffmanTreeCode,
    code_index: c_int,
    bits: c_int,
    n_bits: c_int,
) {
    let depth = unsafe { *code.code_lengths.offset(code_index as isize) };
    let symbol = unsafe { *code.codes.offset(code_index as isize) };
    unsafe {
        vp8l_put_bits(bw, ((bits << depth) | symbol as c_int) as u32, (depth as c_int) + n_bits)
    };
}

#[must_use]
fn store_image_to_bit_mask(
    bw: &mut VP8LBitWriter,
    width: c_int,
    histo_bits: c_int,
    refs: &VP8LBackwardRefs,
    histogram_symbols: *const u32,
    huffman_codes: *const HuffmanTreeCode,
    pic: &WebPPicture,
) -> bool {
    let histo_xsize =
        if histo_bits != 0 { vp8l_sub_sample_size(width as u32, histo_bits as u32) } else { 1 };
    let tile_mask = if histo_bits == 0 { 0 } else { -((1 as c_int) << histo_bits) };
    let mut x = 0;
    let mut y = 0;
    let mut tile_x = x & tile_mask;
    let mut tile_y = y & tile_mask;
    unsafe {
        let mut histogram_ix = (*histogram_symbols.offset(0) >> 8) & 0xffff;
        let mut codes = huffman_codes.offset(5 * histogram_ix as isize);
        let mut c = vp8l_refs_cursor_init(refs);
        while vp8l_refs_cursor_ok(&c) {
            let v = c.cur_pos;
            if (tile_x != (x & tile_mask)) || (tile_y != (y & tile_mask)) {
                tile_x = x & tile_mask;
                tile_y = y & tile_mask;
                histogram_ix = (*histogram_symbols.offset(
                    ((y >> histo_bits) * histo_xsize as c_int + (x >> histo_bits)) as isize,
                ) >> 8)
                    & 0xffff;
                codes = huffman_codes.offset(5 * histogram_ix as isize);
            }
            if pix_or_copy_is_literal(v) {
                let order = [1, 2, 0, 3];
                for k in 0..4 {
                    let code = pix_or_copy_literal(v, order[k]);
                    write_huffman_code(bw, &*codes.offset(k as isize), code as c_int);
                }
            } else if pix_or_copy_is_cache_idx(v) != 0 {
                let code = pix_or_copy_cache_idx(v);
                let literal_ix = 256 + NUM_LENGTH_CODES + code as c_int;
                write_huffman_code(bw, &*codes, literal_ix);
            } else {
                let distance = pix_or_copy_distance(v);
                let len_enc = vp8l_prefix_encode(pix_or_copy_length(v) as c_int);
                write_huffman_code_with_extra_bits(
                    bw,
                    &*codes,
                    256 + len_enc.code,
                    len_enc.extra_bits_value,
                    len_enc.extra_bits,
                );

                // Don't write the distance with the extra bits code since
                // the distance can be up to 18 bits of extra bits, and the prefix
                // 15 bits, totaling to 33, and our PutBits only supports up to 32 bits.
                let dist_enc = vp8l_prefix_encode(distance as c_int);
                write_huffman_code(bw, &*codes.offset(4), dist_enc.code);
                vp8l_put_bits(bw, dist_enc.extra_bits_value as u32, dist_enc.extra_bits);
            }
            x += pix_or_copy_length(v) as c_int;
            while x >= width {
                x -= width;
                y += 1;
            }
            vp8l_refs_cursor_next(&mut c);
        }
        if bw.error != 0 {
            return webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) != 0;
        }
    }
    true
}

/// Special case of EncodeImageInternal() for cache-bits=0, histo_bits=31.
/// pic and percent are for progress.
#[must_use]
unsafe fn encode_image_no_huffman(
    bw: &mut VP8LBitWriter,
    argb: *const u32,
    hash_chain: &mut VP8LHashChain,
    // Array of 1 in rust port context from C usage logic for this function.
    refs_array: &mut VP8LBackwardRefs,
    width: c_int,
    height: c_int,
    quality: c_int,
    low_effort: bool,
    pic: &WebPPicture,
    percent_range: c_int,
    percent: &mut c_int,
) -> bool {
    let mut max_tokens = 0;
    let mut tokens: *mut HuffmanTreeToken = ptr::null_mut();
    let mut huffman_codes: [HuffmanTreeCode; 5] =
        std::array::from_fn(|_| unsafe { MaybeUninit::<HuffmanTreeCode>::zeroed().assume_init() });
    let histogram_symbols = [0u32; 1]; // only one tree, one symbol
    let mut cache_bits = 0;
    let mut histogram_image: *mut VP8LHistogramSet = ptr::null_mut();
    let huff_tree = webp_safe_malloc(3 * CODE_LENGTH_CODES as u64, size_of::<HuffmanTree>())
        as *mut HuffmanTree;
    if huff_tree.is_null() {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }

    // Calculate backward references from ARGB image.
    if unsafe {
        vp8l_hash_chain_fill(
            hash_chain,
            quality,
            argb,
            width,
            height,
            low_effort as c_int,
            pic,
            percent_range / 2,
            percent,
        )
    } == 0
    {
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }
    if unsafe {
        vp8l_get_backward_references(
            width,
            height,
            argb,
            quality,
            0, /* low_effort=0 */
            (VP8LLZ77Type::LZ77Standard as c_int) | (VP8LLZ77Type::LZ77RLE as c_int),
            cache_bits,
            0, /* do_no_cache=0 */
            hash_chain,
            refs_array,
            &mut cache_bits,
            pic,
            percent_range - percent_range / 2,
            percent,
        )
    } == 0
    {
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }
    histogram_image = unsafe { vp8l_allocate_histogram_set(1, cache_bits) };
    if histogram_image.is_null() {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }
    unsafe { vp8l_histogram_set_clear(histogram_image) };

    // Build histogram image and symbols from backward references.
    unsafe {
        vp8l_histogram_store_refs(
            refs_array,
            None, // distance_modifier
            0,    // distance_modifier_arg0
            *(*histogram_image).histograms.offset(0),
        );
    }

    // Create Huffman bit lengths and codes for each histogram image.
    debug_assert!(unsafe { (*histogram_image).size } == 1);
    if !get_huff_bit_lengths_and_codes(unsafe { &*histogram_image }, &mut huffman_codes) {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }

    // No color cache, no Huffman image.
    unsafe { vp8l_put_bits(bw, 0, 1) };

    // Find maximum number of symbols for the huffman tree-set.
    for i in 0..5 {
        let codes = &huffman_codes[i];
        if max_tokens < codes.num_symbols {
            max_tokens = codes.num_symbols;
        }
    }

    tokens =
        webp_safe_malloc(max_tokens as u64, size_of::<HuffmanTreeToken>()) as *mut HuffmanTreeToken;
    if tokens.is_null() {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }

    // Store Huffman codes.
    for i in 0..5 {
        let codes = &huffman_codes[i];
        store_huffman_code(bw, huff_tree, tokens, codes);
        clear_huffman_tree_if_only_one_symbol(&mut huffman_codes[i]);
    }

    // Store actual literals.
    if !store_image_to_bit_mask(
        bw,
        width,
        0,
        refs_array,
        histogram_symbols.as_ptr(),
        huffman_codes.as_ptr(),
        pic,
    ) {
        return goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic);
    }

    // TODO: b/425837989 - To be replaced with RAII
    fn goto_error(
        tokens: *mut HuffmanTreeToken,
        huff_tree: *mut HuffmanTree,
        histogram_image: *mut VP8LHistogramSet,
        huffman_codes: &mut [HuffmanTreeCode],
        pic: &WebPPicture,
    ) -> bool {
        webp_safe_free(tokens.cast());
        webp_safe_free(huff_tree.cast());
        unsafe {
            vp8l_free_histogram_set(histogram_image);
        }
        webp_safe_free(huffman_codes[0].codes.cast());
        pic.error_code == WebPEncodingError::Vp8EncOk
    }

    goto_error(tokens, huff_tree, histogram_image, &mut huffman_codes, pic)
}

/// pic and percent are for progress.
#[must_use]
unsafe fn encode_image_internal(
    bw: &mut VP8LBitWriter,
    argb: *const u32,
    hash_chain: &mut VP8LHashChain,
    refs_array: &mut [VP8LBackwardRefs; 4],
    width: c_int,
    height: c_int,
    quality: c_int,
    low_effort: bool,
    config: &CrunchConfig,
    cache_bits: &mut c_int,
    histogram_bits_in: c_int,
    init_byte_position: size_t,
    hdr_size: &mut c_int,
    data_size: &mut c_int,
    pic: &WebPPicture,
    mut percent_range: c_int,
    percent: &mut c_int,
) -> bool {
    let histogram_image_xysize = (vp8l_sub_sample_size(width as u32, histogram_bits_in as u32)
        * vp8l_sub_sample_size(height as u32, histogram_bits_in as u32))
        as u32;
    let mut remaining_percent = percent_range;
    let mut percent_start = *percent;
    let mut histogram_image: *mut VP8LHistogramSet = ptr::null_mut();
    let mut tmp_histo: *mut VP8LHistogram = ptr::null_mut();
    let mut histogram_image_size = 0;
    let mut bit_array_size = 0;
    let huff_tree = webp_safe_malloc(3 * CODE_LENGTH_CODES as u64, size_of::<HuffmanTree>())
        as *mut HuffmanTree;
    let mut tokens: *mut HuffmanTreeToken = ptr::null_mut();
    let mut huffman_codes: *mut HuffmanTreeCode = ptr::null_mut();
    let histogram_argb =
        webp_safe_malloc(histogram_image_xysize as u64, size_of::<u32>()) as *mut u32;
    let mut bw_init: VP8LBitWriter = unsafe { std::ptr::read(bw) };
    let mut bw_best: VP8LBitWriter = unsafe { std::mem::zeroed() };
    // Histogram image hash chain.
    let mut hash_chain_histogram = MaybeUninit::<VP8LHashChain>::uninit();
    let mut bw_size_best = !(0 as size_t);

    debug_assert!(histogram_bits_in >= MIN_HUFFMAN_BITS);
    debug_assert!(histogram_bits_in <= MAX_HUFFMAN_BITS);
    // debug_assert!(!hdr_size.is_null());
    // debug_assert!(!data_size.is_null());

    unsafe { memset(hash_chain_histogram.as_mut_ptr().cast(), 0, size_of::<VP8LHashChain>()) };
    let mut hash_chain_histogram = unsafe { hash_chain_histogram.assume_init() };

    if unsafe { vp8l_bit_writer_init(&mut bw_best, 0) } == 0 {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(
            tokens,
            huff_tree,
            histogram_image,
            tmp_histo,
            &mut hash_chain_histogram,
            huffman_codes,
            histogram_argb,
            &mut bw_best,
            pic,
        );
    }

    // Make sure we can allocate the different objects.
    if huff_tree.is_null()
        || histogram_argb.is_null()
        || unsafe {
            vp8l_hash_chain_init(&mut hash_chain_histogram, histogram_image_xysize as c_int)
        } == 0
    {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(
            tokens,
            huff_tree,
            histogram_image,
            tmp_histo,
            &mut hash_chain_histogram,
            huffman_codes,
            histogram_argb,
            &mut bw_best,
            pic,
        );
    }

    percent_range = remaining_percent / 5;
    if unsafe {
        vp8l_hash_chain_fill(
            hash_chain,
            quality,
            argb,
            width,
            height,
            low_effort as c_int,
            pic,
            percent_range,
            percent,
        )
    } == 0
    {
        return goto_error(
            tokens,
            huff_tree,
            histogram_image,
            tmp_histo,
            &mut hash_chain_histogram,
            huffman_codes,
            histogram_argb,
            &mut bw_best,
            pic,
        );
    }
    percent_start += percent_range;
    remaining_percent -= percent_range;

    // If the value is different from zero, it has been set during the palette
    // analysis.
    let cache_bits_init = if *cache_bits == 0 { MAX_COLOR_CACHE_BITS } else { *cache_bits };
    // If several iterations will happen, clone into bw_best.
    if (config.sub_configs_size > 1 || config.sub_configs[0].do_no_cache)
        && unsafe { vp8l_bit_writer_clone(bw, &mut bw_best) } == 0
    {
        unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(
            tokens,
            huff_tree,
            histogram_image,
            tmp_histo,
            &mut hash_chain_histogram,
            huffman_codes,
            histogram_argb,
            &mut bw_best,
            pic,
        );
    }

    for sub_configs_idx in 0..config.sub_configs_size {
        let sub_config = &config.sub_configs[sub_configs_idx as usize];
        let mut cache_bits_best = 0;
        let mut i_remaining_percent = remaining_percent / config.sub_configs_size;
        let mut i_percent_range = i_remaining_percent / 4;
        i_remaining_percent -= i_percent_range;

        if unsafe {
            vp8l_get_backward_references(
                width,
                height,
                argb,
                quality,
                low_effort as c_int,
                sub_config.lz77,
                cache_bits_init,
                sub_config.do_no_cache as c_int,
                hash_chain,
                &mut refs_array[0],
                &mut cache_bits_best,
                pic,
                i_percent_range,
                percent,
            )
        } == 0
        {
            return goto_error(
                tokens,
                huff_tree,
                histogram_image,
                tmp_histo,
                &mut hash_chain_histogram,
                huffman_codes,
                histogram_argb,
                &mut bw_best,
                pic,
            );
        }

        for i_cache in 0..(if sub_config.do_no_cache { 2 } else { 1 }) {
            let cache_bits_tmp = if i_cache == 0 { cache_bits_best } else { 0 };
            let mut histogram_bits = histogram_bits_in;
            // Speed-up: no need to study the no-cache case if it was already studied
            // in i_cache == 0.
            if i_cache == 1 && cache_bits_best == 0 {
                break;
            }

            // Reset the bit writer for this iteration.
            unsafe { vp8l_bit_writer_reset(&bw_init, bw) };

            // Build histogram image and symbols from backward references.
            histogram_image = unsafe {
                vp8l_allocate_histogram_set(histogram_image_xysize as c_int, cache_bits_tmp)
            };
            tmp_histo = unsafe { vp8l_allocate_histogram(cache_bits_tmp) };
            if histogram_image.is_null() || tmp_histo.is_null() {
                unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
                return goto_error(
                    tokens,
                    huff_tree,
                    histogram_image,
                    tmp_histo,
                    &mut hash_chain_histogram,
                    huffman_codes,
                    histogram_argb,
                    &mut bw_best,
                    pic,
                );
            }

            i_percent_range = i_remaining_percent / 3;
            i_remaining_percent -= i_percent_range;
            if unsafe {
                vp8l_get_histo_image_symbols(
                    width,
                    height,
                    &mut refs_array[i_cache as usize],
                    quality,
                    low_effort as c_int,
                    histogram_bits,
                    cache_bits_tmp,
                    histogram_image,
                    tmp_histo,
                    histogram_argb,
                    pic,
                    i_percent_range,
                    percent,
                )
            } == 0
            {
                return goto_error(
                    tokens,
                    huff_tree,
                    histogram_image,
                    tmp_histo,
                    &mut hash_chain_histogram,
                    huffman_codes,
                    histogram_argb,
                    &mut bw_best,
                    pic,
                );
            }

            // Create Huffman bit lengths and codes for each histogram image.
            histogram_image_size = unsafe { (*histogram_image).size };
            bit_array_size = 5 * histogram_image_size;
            huffman_codes = webp_safe_calloc(bit_array_size as u64, size_of::<HuffmanTreeCode>())
                as *mut HuffmanTreeCode;
            // Note: some histogram_image entries may point to tmp_histos[], so the
            // latter need to outlive the following call to
            // get_huff_bit_lengths_and_codes().
            if huffman_codes.is_null()
                || !unsafe {
                    get_huff_bit_lengths_and_codes(
                        &*histogram_image,
                        std::slice::from_raw_parts_mut(huffman_codes, bit_array_size as usize),
                    )
                }
            {
                unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) };
                return goto_error(
                    tokens,
                    huff_tree,
                    histogram_image,
                    tmp_histo,
                    &mut hash_chain_histogram,
                    huffman_codes,
                    histogram_argb,
                    &mut bw_best,
                    pic,
                );
            }

            // Free combined histograms.
            unsafe { vp8l_free_histogram_set(histogram_image) };
            histogram_image = ptr::null_mut();

            // Free scratch histograms.
            unsafe { vp8l_free_histogram(tmp_histo) };
            tmp_histo = ptr::null_mut();

            // Color Cache parameters.
            if cache_bits_tmp > 0 {
                unsafe {
                    vp8l_put_bits(bw, 1, 1);
                    vp8l_put_bits(bw, cache_bits_tmp as u32, 4);
                }
            } else {
                unsafe { vp8l_put_bits(bw, 0, 1) };
            }

            // Huffman image + meta huffman.
            let mut current_histogram_image_size = 0;
            for i in 0..histogram_image_xysize {
                unsafe {
                    if *histogram_argb.offset(i as isize) >= current_histogram_image_size {
                        current_histogram_image_size = *histogram_argb.offset(i as isize) + 1;
                    }
                    *histogram_argb.offset(i as isize) <<= 8;
                }
            }

            let write_histogram_image = current_histogram_image_size > 1;
            unsafe { vp8l_put_bits(bw, write_histogram_image as u32, 1) };
            if write_histogram_image {
                unsafe {
                    vp8l_optimize_sampling(
                        histogram_argb,
                        width,
                        height,
                        histogram_bits_in,
                        MAX_HUFFMAN_BITS,
                        &mut histogram_bits,
                    );
                    vp8l_put_bits(bw, (histogram_bits - 2) as u32, 3);
                }
                i_percent_range = i_remaining_percent / 2;
                i_remaining_percent -= i_percent_range;
                if !unsafe {
                    encode_image_no_huffman(
                        bw,
                        histogram_argb,
                        &mut hash_chain_histogram,
                        &mut refs_array[2],
                        vp8l_sub_sample_size(width as u32, histogram_bits as u32) as c_int,
                        vp8l_sub_sample_size(height as u32, histogram_bits as u32) as c_int,
                        quality,
                        low_effort,
                        pic,
                        i_percent_range,
                        percent,
                    )
                } {
                    return goto_error(
                        tokens,
                        huff_tree,
                        histogram_image,
                        tmp_histo,
                        &mut hash_chain_histogram,
                        huffman_codes,
                        histogram_argb,
                        &mut bw_best,
                        pic,
                    );
                }
            }

            // Store Huffman codes.
            {
                let mut max_tokens = 0;
                // Find maximum number of symbols for the huffman tree-set.
                for i in 0..(5 * current_histogram_image_size) as usize {
                    let codes = unsafe { &*huffman_codes.offset(i as isize) };
                    if max_tokens < codes.num_symbols {
                        max_tokens = codes.num_symbols;
                    }
                }
                tokens = webp_safe_malloc(max_tokens as u64, size_of::<HuffmanTreeToken>())
                    as *mut HuffmanTreeToken;
                if tokens.is_null() {
                    unsafe {
                        webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory)
                    };
                    return goto_error(
                        tokens,
                        huff_tree,
                        histogram_image,
                        tmp_histo,
                        &mut hash_chain_histogram,
                        huffman_codes,
                        histogram_argb,
                        &mut bw_best,
                        pic,
                    );
                }
                for i in 0..(5 * current_histogram_image_size) as usize {
                    unsafe {
                        let codes = &*huffman_codes.offset(i as isize);
                        store_huffman_code(bw, huff_tree, tokens, codes);
                        clear_huffman_tree_if_only_one_symbol(
                            &mut *huffman_codes.offset(i as isize),
                        );
                    }
                }
            }
            // Store actual literals.
            let hdr_size_tmp =
                (unsafe { vp8l_bit_writer_num_bytes(bw) } - init_byte_position) as c_int;
            if !unsafe {
                store_image_to_bit_mask(
                    bw,
                    width,
                    histogram_bits,
                    &refs_array[i_cache as usize],
                    histogram_argb,
                    huffman_codes,
                    pic,
                )
            } {
                return goto_error(
                    tokens,
                    huff_tree,
                    histogram_image,
                    tmp_histo,
                    &mut hash_chain_histogram,
                    huffman_codes,
                    histogram_argb,
                    &mut bw_best,
                    pic,
                );
            }
            // Keep track of the smallest image so far.
            if unsafe { vp8l_bit_writer_num_bytes(bw) } < bw_size_best {
                bw_size_best = unsafe { vp8l_bit_writer_num_bytes(bw) };
                *cache_bits = cache_bits_tmp;
                *hdr_size = hdr_size_tmp;
                *data_size = (unsafe { vp8l_bit_writer_num_bytes(bw) }
                    - init_byte_position
                    - *hdr_size as size_t) as c_int;
                unsafe { vp8l_bit_writer_swap(bw, &mut bw_best) };
            }
            webp_safe_free(tokens as *mut c_void);
            tokens = ptr::null_mut();
            if !huffman_codes.is_null() {
                unsafe { webp_safe_free((*huffman_codes).codes as *mut c_void) };
                webp_safe_free(huffman_codes as *mut c_void);
                huffman_codes = ptr::null_mut();
            }
        }
    }
    unsafe { vp8l_bit_writer_swap(bw, &mut bw_best) };

    if unsafe { webp_report_progress(pic, percent_start + remaining_percent, percent) } == 0 {
        return goto_error(
            tokens,
            huff_tree,
            histogram_image,
            tmp_histo,
            &mut hash_chain_histogram,
            huffman_codes,
            histogram_argb,
            &mut bw_best,
            pic,
        );
    }

    fn goto_error(
        tokens: *mut HuffmanTreeToken,
        huff_tree: *mut HuffmanTree,
        histogram_image: *mut VP8LHistogramSet,
        tmp_histo: *mut VP8LHistogram,
        hash_chain_histogram: *mut VP8LHashChain,
        huffman_codes: *mut HuffmanTreeCode,
        histogram_argb: *mut u32,
        bw_best: *mut VP8LBitWriter,
        pic: &WebPPicture,
    ) -> bool {
        webp_safe_free(tokens.cast());
        webp_safe_free(huff_tree.cast());
        unsafe {
            vp8l_free_histogram_set(histogram_image);
            vp8l_free_histogram(tmp_histo);
            vp8l_hash_chain_clear(hash_chain_histogram);
            if !huffman_codes.is_null() {
                webp_safe_free((*huffman_codes).codes.cast());
                webp_safe_free(huffman_codes.cast());
            }
            webp_safe_free(histogram_argb.cast());
            vp8l_bit_writer_wipe_out(bw_best);
            (*pic).error_code == WebPEncodingError::Vp8EncOk
        }
    }

    goto_error(
        tokens,
        huff_tree,
        histogram_image,
        tmp_histo,
        &mut hash_chain_histogram,
        huffman_codes,
        histogram_argb,
        &mut bw_best,
        pic,
    )
}

// -----------------------------------------------------------------------------
// Transforms

fn apply_subtract_green(
    enc: &mut VP8LEncoder,
    width: c_int,
    height: c_int,
    bw: &mut VP8LBitWriter,
) {
    unsafe {
        vp8l_put_bits(bw, TRANSFORM_PRESENT, 1);
        vp8l_put_bits(bw, VP8LImageTransformType::SubtractGreenTransform as u32, 2);
    }
    unsafe {
        VP8LSubtractGreenFromBlueAndRed.expect("VP8LSubtractGreenFromBlueAndRed must be set")(
            enc.argb,
            width * height,
        )
    };
}

#[must_use]
fn apply_predict_filter(
    enc: &mut VP8LEncoder,
    width: c_int,
    height: c_int,
    quality: c_int,
    low_effort: bool,
    used_subtract_green: bool,
    bw: &mut VP8LBitWriter,
    percent_range: c_int,
    percent: &mut c_int,
    best_bits: &mut c_int,
) -> bool {
    let near_lossless_strength =
        if enc.use_palette != 0 { 100 } else { unsafe { (*enc.config).near_lossless } };
    let max_bits = clamp_bits(
        width,
        height,
        enc.predictor_transform_bits,
        MIN_TRANSFORM_BITS as c_int,
        MAX_TRANSFORM_BITS as c_int,
        MAX_PREDICTOR_IMAGE_SIZE,
    );
    let min_bits = clamp_bits(
        width,
        height,
        max_bits
            - 2 * unsafe { (if (*enc.config).method > 4 { (*enc.config).method - 4 } else { 0 }) },
        MIN_TRANSFORM_BITS as c_int,
        MAX_TRANSFORM_BITS as c_int,
        MAX_PREDICTOR_IMAGE_SIZE,
    );

    if unsafe {
        vp8l_residual_image(
            width,
            height,
            min_bits,
            max_bits,
            low_effort as c_int,
            enc.argb,
            enc.argb_scratch,
            enc.transform_data,
            near_lossless_strength,
            (*enc.config).exact,
            c_int::from(used_subtract_green),
            enc.pic,
            percent_range / 2,
            percent,
            best_bits,
        )
    } == 0
    {
        return false;
    }
    unsafe {
        vp8l_put_bits(bw, TRANSFORM_PRESENT, 1);
        vp8l_put_bits(bw, VP8LImageTransformType::PredictorTransform as u32, 2);
        debug_assert!(
            *best_bits as usize >= MIN_TRANSFORM_BITS && *best_bits as usize <= MAX_TRANSFORM_BITS
        );
        vp8l_put_bits(bw, *best_bits as u32 - MIN_TRANSFORM_BITS as u32, NUM_TRANSFORM_BITS);
    }
    unsafe {
        encode_image_no_huffman(
            bw,
            enc.transform_data,
            &mut enc.hash_chain,
            &mut enc.refs[0],
            vp8l_sub_sample_size(width as u32, *best_bits as u32) as c_int,
            vp8l_sub_sample_size(height as u32, *best_bits as u32) as c_int,
            quality,
            low_effort,
            &*enc.pic,
            percent_range - percent_range / 2,
            percent,
        )
    }
}

#[must_use]
fn apply_cross_color_filter(
    enc: &mut VP8LEncoder,
    width: c_int,
    height: c_int,
    quality: c_int,
    low_effort: bool,
    bw: &mut VP8LBitWriter,
    percent_range: c_int,
    percent: &mut c_int,
    best_bits: &mut c_int,
) -> bool {
    let min_bits = enc.cross_color_transform_bits;

    if unsafe {
        vp8l_color_space_transform(
            width,
            height,
            min_bits,
            quality,
            enc.argb,
            enc.transform_data,
            enc.pic,
            percent_range / 2,
            percent,
            best_bits,
        )
    } == 0
    {
        return false;
    }
    unsafe {
        vp8l_put_bits(bw, TRANSFORM_PRESENT, 1);
        vp8l_put_bits(bw, VP8LImageTransformType::CrossColorTransform as u32, 2);
        debug_assert!(
            *best_bits as usize >= MIN_TRANSFORM_BITS && *best_bits as usize <= MAX_TRANSFORM_BITS
        );
        vp8l_put_bits(bw, *best_bits as u32 - MIN_TRANSFORM_BITS as u32, NUM_TRANSFORM_BITS);
    }
    unsafe {
        encode_image_no_huffman(
            bw,
            enc.transform_data,
            &mut enc.hash_chain,
            &mut enc.refs[0],
            vp8l_sub_sample_size(width as u32, *best_bits as u32) as c_int,
            vp8l_sub_sample_size(height as u32, *best_bits as u32) as c_int,
            quality,
            low_effort,
            &*enc.pic,
            percent_range - percent_range / 2,
            percent,
        )
    }
}

// -----------------------------------------------------------------------------

/// # Safety
/// The caller must ensure:
/// - `pic` is non-null, properly aligned for `WebPPicture`, and points to a live, initialized
///   `WebPPicture` within a single allocation valid for reads of `size_of::<WebPPicture>()` bytes
///   for the duration of the call.
/// - `(*pic).writer` is `Some(writer)` and is safe to call with the 21-byte RIFF header slice and
///   `pic` without invalidating `pic`.
#[must_use]
unsafe fn write_riff_header(pic: *const WebPPicture, riff_size: size_t, vp8l_size: size_t) -> bool {
    let mut riff: [u8; RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE + VP8L_SIGNATURE_SIZE] = [
        b'R',
        b'I',
        b'F',
        b'F',
        0,
        0,
        0,
        0,
        b'W',
        b'E',
        b'B',
        b'P',
        b'V',
        b'P',
        b'8',
        b'L',
        0,
        0,
        0,
        0,
        VP8L_MAGIC_BYTE,
    ];
    // SAFETY: `riff` has length `RIFF_HEADER_SIZE + CHUNK_HEADER_SIZE + VP8L_SIGNATURE_SIZE` (21),
    // so both `TAG_SIZE` (4) and `RIFF_HEADER_SIZE + TAG_SIZE` (16) have at least 4 writable bytes.
    unsafe {
        put_le32(riff[TAG_SIZE..].as_mut_ptr(), riff_size as u32);
        put_le32(riff[(RIFF_HEADER_SIZE + TAG_SIZE)..].as_mut_ptr(), vp8l_size as u32);
    }
    // SAFETY: By `# Safety`, `pic` is valid for reads and `(*pic).writer` is safe to invoke with
    // `riff` and `pic`.
    unsafe {
        (*pic).writer.expect("writer must be set")(riff.as_ptr(), size_of_val(&riff), pic) != 0
    }
}

#[must_use]
fn write_image_size(pic: &WebPPicture, bw: &mut VP8LBitWriter) -> bool {
    let width = pic.width - 1;
    let height = pic.height - 1;
    debug_assert!(width < WEBP_MAX_DIMENSION as c_int && height < WEBP_MAX_DIMENSION as c_int);

    unsafe {
        vp8l_put_bits(bw, width as u32, VP8L_IMAGE_SIZE_BITS);
        vp8l_put_bits(bw, height as u32, VP8L_IMAGE_SIZE_BITS);
    }
    bw.error == 0
}

#[must_use]
fn write_real_alpha_and_version(bw: &mut VP8LBitWriter, has_alpha: c_int) -> bool {
    unsafe {
        vp8l_put_bits(bw, has_alpha as u32, 1);
        vp8l_put_bits(bw, VP8L_VERSION, VP8L_VERSION_BITS);
    }
    bw.error == 0
}

/// # Safety
/// The caller must ensure:
/// - `pic` is non-null, properly aligned for `WebPPicture`, and points to a live, initialized
///   `WebPPicture` within a single allocation valid for reads and derived from a pointer with
///   exclusive write provenance for writing `(*pic).error_code` (with no overlapping
///   `&WebPPicture` reference live during the call).
/// - If `bw.error == 0`, `(*pic).writer` is `Some(writer)` and is safe to call with the finished
///   bit-writer slices and `pic` without invalidating `pic` or `bw`.
/// - `bw` is an initialized `VP8LBitWriter` valid for `vp8l_bit_writer_finish` and
///   `vp8l_bit_writer_num_bytes`.
#[must_use]
unsafe fn write_image(
    pic: *const WebPPicture,
    bw: &mut VP8LBitWriter,
    coded_size: &mut size_t,
) -> bool {
    // SAFETY: `bw` is an initialized, exclusively borrowed `VP8LBitWriter` per `# Safety`.
    let webpll_data = unsafe { vp8l_bit_writer_finish(bw) };
    // SAFETY: `bw` is an initialized `VP8LBitWriter` per `# Safety`.
    let webpll_size = unsafe { vp8l_bit_writer_num_bytes(bw) };
    let vp8l_size = VP8L_SIGNATURE_SIZE + webpll_size;
    let pad = vp8l_size & 1;
    let riff_size = TAG_SIZE + CHUNK_HEADER_SIZE + vp8l_size + pad;
    *coded_size = 0;

    if bw.error != 0 {
        // SAFETY: `pic` is valid for reads and exclusive writes to `error_code` per `# Safety`.
        return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) }
            != 0;
    }

    // SAFETY: `pic` is valid for reads and `(*pic).writer` is safe to invoke with the RIFF header
    // and finished `webpll_data[..webpll_size]` buffer per `# Safety`.
    if unsafe {
        !write_riff_header(pic, riff_size, vp8l_size)
            || (*pic).writer.expect("writer must be set")(webpll_data, webpll_size, pic) == 0
    } {
        // SAFETY: `pic` is valid for reads and exclusive writes to `error_code` per `# Safety`.
        return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorBadWrite) }
            != 0;
    }

    if pad != 0 {
        let pad_byte = [0u8; 1];
        // SAFETY: `pic` is valid for reads and `(*pic).writer` is safe to invoke with `pad_byte`
        // per `# Safety`.
        if unsafe { (*pic).writer.expect("writer must be set")(pad_byte.as_ptr(), 1, pic) } == 0 {
            // SAFETY: `pic` is valid for reads and exclusive writes to `error_code` per `# Safety`.
            return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorBadWrite) }
                != 0;
        }
    }
    *coded_size = CHUNK_HEADER_SIZE + riff_size;
    true
}

// -----------------------------------------------------------------------------

fn clear_transform_buffer(enc: &mut VP8LEncoder) {
    webp_safe_free(enc.transform_mem.cast());
    enc.transform_mem = ptr::null_mut();
    enc.transform_mem_size = 0;
}

/// Allocates the memory for argb (W x H) buffer, 2 rows of context for
/// prediction and transform data.
/// Flags influencing the memory allocated:
///  enc->transform_bits
///  enc->use_predict, enc->use_cross_color
#[must_use]
fn allocate_transform_buffer(enc: &mut VP8LEncoder, width: c_int, height: c_int) -> bool {
    let image_size = width as u64 * height as u64;
    // vp8l_residual_image needs room for 2 scanlines of uint32 pixels with an extra
    // pixel in each, plus 2 regular scanlines of bytes.
    // TODO(skal): Clean up by using arithmetic in bytes instead of words.
    let argb_scratch_size = if enc.use_predict != 0 {
        (width as usize + 1) * 2 + (width as usize * 2 + size_of::<u32>() - 1) / size_of::<u32>()
    } else {
        0
    };
    let transform_data_size = if enc.use_predict != 0 || enc.use_cross_color != 0 {
        vp8l_sub_sample_size(width as u32, MIN_TRANSFORM_BITS as u32) as u64
            * vp8l_sub_sample_size(height as u32, MIN_TRANSFORM_BITS as u32) as u64
    } else {
        0
    };
    let max_alignment_in_words = (WEBP_ALIGN_CST + size_of::<u32>() - 1) / size_of::<u32>();
    let mem_size = image_size
        + max_alignment_in_words as u64
        + argb_scratch_size as u64
        + max_alignment_in_words as u64
        + transform_data_size;
    let mut mem = enc.transform_mem;
    if mem.is_null() || mem_size > enc.transform_mem_size as u64 {
        clear_transform_buffer(enc);
        mem = webp_safe_malloc(mem_size, size_of::<u32>()) as *mut u32;
        if mem.is_null() {
            return unsafe {
                webp_encoding_set_error(enc.pic, WebPEncodingError::Vp8EncErrorOutOfMemory)
            } != 0;
        }
        enc.transform_mem = mem;
        enc.transform_mem_size = mem_size as size_t;
        enc.argb_content = VP8LEncoderARGBContent::EncoderNone;
    }
    enc.argb = mem;
    mem = webp_align(unsafe { mem.offset(image_size as isize) });
    enc.argb_scratch = mem;
    mem = webp_align(unsafe { mem.offset(argb_scratch_size as isize) });
    enc.transform_data = mem;

    enc.current_width = width;
    true
}

#[must_use]
fn make_input_image_copy(enc: &mut VP8LEncoder) -> bool {
    let picture = unsafe { &*enc.pic };
    let width = picture.width;
    let height = picture.height;

    if !allocate_transform_buffer(enc, width, height) {
        return false;
    }
    if enc.argb_content == VP8LEncoderARGBContent::EncoderARGB {
        return true;
    }

    {
        let mut dst = enc.argb;
        let mut src = picture.argb;
        for y in 0..height {
            unsafe {
                memcpy(dst.cast(), src.cast(), width as usize * size_of::<u32>());
                dst = dst.offset(width as isize);
                src = src.offset(picture.argb_stride as isize);
            }
        }
    }
    enc.argb_content = VP8LEncoderARGBContent::EncoderARGB;
    debug_assert!(enc.current_width == width);
    true
}

// -----------------------------------------------------------------------------

const APPLY_PALETTE_GREEDY_MAX: c_int = 4;

#[inline(always)]
fn search_color_greedy(palette: &[u32], palette_size: c_int, color: u32) -> u32 {
    debug_assert!(palette_size < APPLY_PALETTE_GREEDY_MAX);
    debug_assert!(3 == APPLY_PALETTE_GREEDY_MAX - 1);
    if color == palette[0] {
        return 0;
    }
    if color == palette[1] {
        return 1;
    }
    if color == palette[2] {
        return 2;
    }
    3
}

#[inline(always)]
fn apply_palette_hash0(color: u32) -> u32 {
    // Focus on the green color.
    (color >> 8) & 0xff
}

const PALETTE_INV_SIZE_BITS: usize = 11;
const PALETTE_INV_SIZE: usize = 1 << PALETTE_INV_SIZE_BITS;

#[inline(always)]
fn apply_palette_hash1(color: u32) -> u32 {
    // Forget about alpha.
    ((color & 0x00ffffff).wrapping_mul(4222244071)) >> (32 - PALETTE_INV_SIZE_BITS)
}

#[inline(always)]
fn apply_palette_hash2(color: u32) -> u32 {
    // Forget about alpha.
    ((color & 0x00ffffff).wrapping_mul((1 << 31) - 1)) >> (32 - PALETTE_INV_SIZE_BITS)
}

/// Use 1 pixel cache for ARGB pixels.
#[inline(always)]
fn apply_palette_for(
    src: &mut *const u32,
    src_stride: c_int,
    dst: &mut *mut u32,
    dst_stride: c_int,
    palette: &[u32],
    width: c_int,
    height: c_int,
    xbits: c_int,
    tmp_row: &mut [u8],
    color_index: impl Fn(u32) -> u32,
) {
    let mut prev_pix = palette[0];
    let mut prev_idx = 0;
    for y in 0..height {
        for x in 0..width {
            let pix = unsafe { *(*src).add(x as usize) };
            if pix != prev_pix {
                prev_idx = color_index(pix);
                prev_pix = pix;
            }
            tmp_row[x as usize] = prev_idx as u8;
        }
        unsafe {
            VP8LBundleColorMap.expect("VP8LBundleColorMap must be set")(
                tmp_row.as_ptr(),
                width,
                xbits,
                *dst,
            );
        }
        *src = unsafe { (*src).wrapping_offset(src_stride as isize) };
        *dst = unsafe { (*dst).wrapping_offset(dst_stride as isize) };
    }
}

/// Remap argb values in src[] to packed palettes entries in dst[]
/// using 'row' as a temporary buffer of size 'width'.
/// We assume that all src[] values have a corresponding entry in the palette.
/// Note: src[] can be the same as dst[]
#[must_use]
fn apply_palette(
    mut src: *const u32,
    src_stride: c_int,
    mut dst: *mut u32,
    dst_stride: c_int,
    palette: &[u32],
    palette_size: c_int,
    width: c_int,
    height: c_int,
    xbits: c_int,
    pic: &WebPPicture,
) -> bool {
    // TODO(skal): this tmp buffer is not needed if VP8LBundleColorMap() can be
    // made to work in-place.
    let tmp_row = if width > 0 { try_vec_filled(width as usize, 0) } else { None };
    let Some(mut tmp_row) = tmp_row else {
        return unsafe { webp_encoding_set_error(pic, WebPEncodingError::Vp8EncErrorOutOfMemory) }
            != 0;
    };

    if (palette_size < APPLY_PALETTE_GREEDY_MAX) {
        apply_palette_for(
            &mut src,
            src_stride,
            &mut dst,
            dst_stride,
            palette,
            width,
            height,
            xbits,
            &mut tmp_row,
            |pix| search_color_greedy(palette, palette_size, pix),
        );
    } else {
        let mut buffer = [0u16; PALETTE_INV_SIZE];
        let hash_functions = [apply_palette_hash0, apply_palette_hash1, apply_palette_hash2];

        // Try to find a perfect hash function able to go from a color to an index
        // within 1 << PALETTE_INV_SIZE_BITS in order to build a hash map to go
        // from color to index in palette.
        let mut i = 3;
        for candidate in 0..3 {
            let mut use_lut = true;
            // Set each element in buffer to max uint16_t.
            unsafe {
                memset(buffer.as_mut_ptr().cast(), 0xff, size_of_val(&buffer));
            }
            for j in 0..palette_size {
                let ind = hash_functions[candidate](palette[j as usize]);
                if buffer[ind as usize] != 0xffff {
                    use_lut = false;
                    break;
                } else {
                    buffer[ind as usize] = j as u16;
                }
            }
            if use_lut {
                i = candidate;
                break;
            }
        }

        if (i == 0) {
            apply_palette_for(
                &mut src,
                src_stride,
                &mut dst,
                dst_stride,
                palette,
                width,
                height,
                xbits,
                &mut tmp_row,
                |pix| buffer[apply_palette_hash0(pix) as usize] as u32,
            );
        } else if (i == 1) {
            apply_palette_for(
                &mut src,
                src_stride,
                &mut dst,
                dst_stride,
                palette,
                width,
                height,
                xbits,
                &mut tmp_row,
                |pix| buffer[apply_palette_hash1(pix) as usize] as u32,
            );
        } else if (i == 2) {
            apply_palette_for(
                &mut src,
                src_stride,
                &mut dst,
                dst_stride,
                palette,
                width,
                height,
                xbits,
                &mut tmp_row,
                |pix| buffer[apply_palette_hash2(pix) as usize] as u32,
            );
        } else {
            let mut idx_map = [0u32; MAX_PALETTE_SIZE];
            let mut palette_sorted = [0u32; MAX_PALETTE_SIZE];
            prepare_map_to_palette(
                palette.as_ptr(),
                palette_size as u32,
                palette_sorted.as_mut_ptr(),
                idx_map.as_mut_ptr(),
            );
            apply_palette_for(
                &mut src,
                src_stride,
                &mut dst,
                dst_stride,
                palette,
                width,
                height,
                xbits,
                &mut tmp_row,
                |pix| {
                    idx_map
                        [search_color_no_idx(palette_sorted.as_ptr(), pix, palette_size) as usize]
                },
            );
        }
    }
    true
}

/// Note: Expects "enc.palette" to be set properly.
#[must_use]
fn map_image_from_palette(enc: &mut VP8LEncoder) -> bool {
    let pic = unsafe { &*enc.pic };
    let width = pic.width;
    let height = pic.height;
    let palette = enc.palette;
    let palette_size = enc.palette_size;
    // Replace each input pixel by corresponding palette index.
    // This is done line by line.
    let xbits = if palette_size <= 4 {
        if palette_size <= 2 {
            3
        } else {
            2
        }
    } else if palette_size <= 16 {
        1
    } else {
        0
    };

    if !allocate_transform_buffer(enc, vp8l_sub_sample_size(width as u32, xbits) as c_int, height) {
        return false;
    }
    if !apply_palette(
        pic.argb,
        pic.argb_stride,
        enc.argb,
        enc.current_width,
        &palette,
        palette_size,
        width,
        height,
        xbits as c_int,
        pic,
    ) {
        return false;
    }
    enc.argb_content = VP8LEncoderARGBContent::EncoderPalette;
    true
}

/// Save palette[] to bitstream.
#[must_use]
fn encode_palette(
    bw: &mut VP8LBitWriter,
    low_effort: bool,
    enc: &mut VP8LEncoder,
    percent_range: c_int,
    percent: &mut c_int,
) -> bool {
    let mut tmp_palette = [0u32; MAX_PALETTE_SIZE];
    let palette_size = enc.palette_size;
    let palette = enc.palette;
    // If the last element is 0, do not store it and count on automatic palette
    // 0-filling. This can only happen if there is no pixel packing, hence if
    // there are strictly more than 16 colors (after 0 is removed).
    let encoded_palette_size = if enc.palette[palette_size as usize - 1] == 0 && palette_size > 17 {
        palette_size - 1
    } else {
        palette_size
    };
    unsafe {
        vp8l_put_bits(bw, TRANSFORM_PRESENT, 1);
        vp8l_put_bits(bw, VP8LImageTransformType::ColorIndexingTransform as u32, 2);
        debug_assert!(palette_size >= 1 && palette_size <= MAX_PALETTE_SIZE as c_int);
        vp8l_put_bits(bw, encoded_palette_size as u32 - 1, 8);
    }
    for i in (1..=(encoded_palette_size - 1)).rev() {
        tmp_palette[i as usize] = vp8l_sub_pixels(palette[i as usize], palette[i as usize - 1]);
    }
    tmp_palette[0] = palette[0];
    unsafe {
        encode_image_no_huffman(
            bw,
            tmp_palette.as_ptr(),
            &mut enc.hash_chain,
            &mut enc.refs[0],
            encoded_palette_size,
            1,
            /* quality= */ 20,
            low_effort,
            &*enc.pic,
            percent_range,
            percent,
        )
    }
}

// -----------------------------------------------------------------------------
// VP8LEncoder

/// # Safety
/// The caller must ensure:
/// - `picture` is non-null, properly aligned for `WebPPicture`, and points to a live, initialized
///   `WebPPicture` within a single allocation valid for reads of `size_of::<WebPPicture>()` bytes
///   and, if allocation fails while `(*picture).error_code == WebPEncodingError::Vp8EncOk`,
///   derived from a pointer with exclusive write provenance for writing `(*picture).error_code`
///   via `webp_encoding_set_error`.
/// - `config` and `picture` are stored in the returned `VP8LEncoder` without dereferencing on
///   success; if subsequent operations dereference them, they must remain valid for the encoder's
///   lifetime.
/// - On non-null return, the returned pointer is a live, exclusively owned, properly aligned,
///   zero-initialized `VP8LEncoder` allocated by `webp_safe_calloc` and must be freed via
///   `vp8l_encoder_delete`.
#[must_use]
unsafe fn vp8l_encoder_new(
    config: *const WebPConfig,
    picture: *const WebPPicture,
) -> *mut VP8LEncoder {
    let enc = webp_safe_calloc(1, size_of::<VP8LEncoder>()) as *mut VP8LEncoder;
    if enc.is_null() {
        // SAFETY: By `# Safety`, `picture` is non-null, properly aligned, and points to a live,
        // initialized `WebPPicture` valid for reading `error_code` and exclusive writes to
        // `error_code` when `Vp8EncOk`.
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
        return ptr::null_mut();
    }
    // SAFETY: `enc` is non-null (checked above), exclusively owned, properly aligned for
    // `VP8LEncoder` (allocated by `webp_safe_calloc` for `size_of::<VP8LEncoder>()` bytes), and
    // zero-initialized (a valid representation for all `VP8LEncoder` fields, including
    // `VP8LEncoderARGBContent::EncoderNone == 0`).
    unsafe {
        (*enc).config = config;
        (*enc).pic = picture;
        (*enc).argb_content = VP8LEncoderARGBContent::EncoderNone;
    }
    // SAFETY: `VP8LEncDspInit` performs one-time synchronized initialization of global lossless
    // encoder DSP function pointers.
    unsafe {
        VP8LEncDspInit();
    }

    enc
}

/// # Safety
/// The caller must ensure:
/// - Either `enc` is null (a no-op), or:
///   - `enc` is properly aligned for `VP8LEncoder`, points to a live, initialized `VP8LEncoder`
///     within a single allocation of `size_of::<VP8LEncoder>()` bytes allocated by
///     `webp_safe_calloc` / `webp_safe_malloc` (as returned by `vp8l_encoder_new`), and is
///     exclusively accessible (no aliasing references exist) for the duration of the call.
///   - `(*enc).hash_chain.offset_length`, every block pointer reachable from `(*enc).refs[0..4]`
///     (`refs` and `free_blocks` lists), and `(*enc).transform_mem` are each either null or live,
///     exclusively owned allocations from `webp_safe_malloc` / `webp_safe_calloc` not yet freed.
///   - For each `i in 0..4`, `(*enc).refs[i].tail` is either null or a live, properly aligned,
///     exclusively writable `*mut PixOrCopyBlock` pointer; every non-null `PixOrCopyBlock`
///     reachable from `(*enc).refs[i].refs` or `(*enc).refs[i].free_blocks` is initialized and
///     valid for reading `.next`; and the `refs` and `free_blocks` lists are acyclic and disjoint
///     (no shared nodes that would cause a double-free).
///   - `enc` is not dereferenced or freed again after this call returns.
unsafe fn vp8l_encoder_delete(enc: *mut VP8LEncoder) {
    if !enc.is_null() {
        // SAFETY: `enc` is non-null (checked above) and, by `# Safety`, `(*enc).hash_chain` is a
        // live, exclusively accessible `VP8LHashChain` whose `offset_length` is null or an owned
        // `webp_safe_malloc` allocation. Using `&raw mut` avoids retagging `(*enc).refs`.
        unsafe {
            vp8l_hash_chain_clear(&raw mut (*enc).hash_chain);
        }
        for i in 0..4 {
            // SAFETY: `enc` is non-null and, by `# Safety`, `(*enc).refs[i]` is a live,
            // exclusively accessible `VP8LBackwardRefs` with valid `tail` and acyclic, disjoint
            // owned block lists. Using `&raw mut` preserves `(*enc).refs[i].tail` provenance.
            unsafe {
                vp8l_backward_refs_clear(&raw mut (*enc).refs[i]);
            }
        }
        // SAFETY: `enc` is non-null, properly aligned, live, initialized, and exclusively
        // accessible per `# Safety`; all `(*enc).refs[i].tail` writes above have completed.
        clear_transform_buffer(unsafe { &mut *enc });
        webp_safe_free(enc.cast());
    }
}

// -----------------------------------------------------------------------------
// Main call

struct StreamEncodeContext {
    config: *const WebPConfig,
    picture: *const WebPPicture,
    bw: *mut VP8LBitWriter,
    enc: *mut VP8LEncoder,
    crunch_configs: [CrunchConfig; CRUNCH_CONFIGS_MAX],
    num_crunch_configs: c_int,
    red_and_blue_transformed_always_zero: c_int,
    stats: *mut WebPAuxStats,
}

#[must_use]
unsafe extern "C" fn encode_stream_hook(input: *mut c_void, data2: *mut c_void) -> c_int {
    let params = input as *mut StreamEncodeContext;
    let config = unsafe { (*params).config };
    let picture = unsafe { (*params).picture };
    let bw = unsafe { (*params).bw };
    let enc = unsafe { (*params).enc };
    let crunch_configs = unsafe { &mut (*params).crunch_configs };
    let num_crunch_configs = unsafe { (*params).num_crunch_configs };
    let red_and_blue_transformed_always_zero =
        unsafe { (*params).red_and_blue_transformed_always_zero };
    let stats = if cfg!(not(feature = "webp_disable_stats")) {
        unsafe { (*params).stats }
    } else {
        ptr::null_mut()
    };
    let quality = unsafe { (*config).quality } as c_int;
    let low_effort = unsafe { (*config).method } == 0;
    let width = if cfg!(feature = "webp_near_lossless") { unsafe { (*picture).width } } else { 0 };
    let height = unsafe { (*picture).height };
    let byte_position = unsafe { vp8l_bit_writer_num_bytes(bw) };
    let mut percent = 2; // for WebPProgressHook
    let mut hdr_size = 0;
    let mut data_size = 0;
    let mut best_size: size_t = !0;
    let mut bw_init: VP8LBitWriter = unsafe { std::ptr::read(bw) };
    let mut bw_best: VP8LBitWriter = unsafe { std::mem::zeroed() };
    let mut tested_palettes =
        [[0u32; MAX_PALETTE_SIZE]; PaletteSorting::PaletteSortingNum as usize];
    let mut num_tested_palettes: usize = 0;

    if unsafe { vp8l_bit_writer_init(&mut bw_best, 0) } == 0
        || (num_crunch_configs > 1 && unsafe { vp8l_bit_writer_clone(bw, &mut bw_best) } == 0)
    {
        unsafe { webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory) };
        return goto_error(&mut bw_best, params);
    }

    for idx in 0..num_crunch_configs {
        let mut predictor_transform_bits = 0;
        let mut cross_color_transform_bits = 0;
        let entropy_idx = crunch_configs[idx as usize].entropy_idx;
        let mut remaining_percent = 97 / num_crunch_configs;
        unsafe {
            (*enc).use_palette = ((entropy_idx == EntropyIx::Palette as c_int)
                || (entropy_idx == EntropyIx::PaletteAndSpatial as c_int))
                as c_int;
            (*enc).use_subtract_green = ((entropy_idx == EntropyIx::SubGreen as c_int)
                || (entropy_idx == EntropyIx::SpatialSubGreen as c_int))
                as c_int;
            (*enc).use_predict = ((entropy_idx == EntropyIx::Spatial as c_int)
                || (entropy_idx == EntropyIx::SpatialSubGreen as c_int)
                || (entropy_idx == EntropyIx::PaletteAndSpatial as c_int))
                as c_int;
            // When using a palette, R/B==0, hence no need to test for cross-color.
            if low_effort || (*enc).use_palette != 0 {
                (*enc).use_cross_color = 0;
            } else {
                (*enc).use_cross_color =
                    if red_and_blue_transformed_always_zero != 0 { 0 } else { (*enc).use_predict };
            }
            // Reset any parameter in the encoder that is set in the previous iteration.
            (*enc).cache_bits = 0;
            vp8l_backward_refs_clear(&mut (*enc).refs[0]);
            vp8l_backward_refs_clear(&mut (*enc).refs[1]);
        }

        if cfg!(feature = "webp_near_lossless") {
            // Apply near-lossless preprocessing.
            let use_near_lossless = unsafe {
                (*config).near_lossless < 100 && (*enc).use_palette == 0 && (*enc).use_predict == 0
            };
            if use_near_lossless {
                if !unsafe { allocate_transform_buffer(&mut *enc, width, height) } {
                    return goto_error(&mut bw_best, params);
                }
                if unsafe {
                    ((*enc).argb_content != VP8LEncoderARGBContent::EncoderNearLossless)
                        && vp8_apply_near_lossless(picture, (*config).near_lossless, (*enc).argb)
                            == 0
                } {
                    unsafe {
                        webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
                    }
                    return goto_error(&mut bw_best, params);
                }
                unsafe { (*enc).argb_content = VP8LEncoderARGBContent::EncoderNearLossless };
            } else {
                unsafe { (*enc).argb_content = VP8LEncoderARGBContent::EncoderNone };
            }
        } else {
            unsafe { (*enc).argb_content = VP8LEncoderARGBContent::EncoderNone };
        }

        // Encode palette
        if unsafe { (*enc).use_palette } != 0 {
            let mut is_duplicate = false;
            let palette_len = unsafe { (*enc).palette_size } as usize;
            if unsafe {
                palette_sort(
                    crunch_configs[idx as usize].palette_sorting_type,
                    (*enc).pic,
                    (*enc).palette_sorted.as_ptr(),
                    (*enc).palette_size as u32,
                    (*enc).palette.as_mut_ptr(),
                )
            } == 0
            {
                unsafe {
                    webp_encoding_set_error((*enc).pic, WebPEncodingError::Vp8EncErrorOutOfMemory);
                }
                return goto_error(&mut bw_best, params);
            }
            if idx == 0
                || crunch_configs[idx as usize].entropy_idx
                    != crunch_configs[(idx - 1) as usize].entropy_idx
            {
                num_tested_palettes = 0;
            }
            let enc_palette = unsafe {
                std::slice::from_raw_parts((&raw const (*enc).palette).cast::<u32>(), palette_len)
            };
            for p in 0..num_tested_palettes {
                if &tested_palettes[p][..palette_len] == enc_palette {
                    is_duplicate = true;
                    break;
                }
            }
            if is_duplicate {
                if unsafe {
                    webp_report_progress(picture, percent + remaining_percent, &mut percent)
                } == 0
                {
                    return goto_error(&mut bw_best, params);
                }
                continue;
            }
            debug_assert!(num_tested_palettes < PaletteSorting::PaletteSortingNum as usize);
            tested_palettes[num_tested_palettes][..palette_len].copy_from_slice(enc_palette);
            num_tested_palettes += 1;
            let percent_range = remaining_percent / 4;
            if !unsafe {
                encode_palette(&mut *bw, low_effort, &mut *enc, percent_range, &mut percent)
            } {
                return goto_error(&mut bw_best, params);
            }
            remaining_percent -= percent_range;
            if !unsafe { map_image_from_palette(&mut *enc) } {
                return goto_error(&mut bw_best, params);
            }
            // If using a color cache, do not have it bigger than the number of
            // colors.
            if unsafe { (*enc).palette_size } < (1 << MAX_COLOR_CACHE_BITS) {
                unsafe { (*enc).cache_bits = BitsLog2Floor((*enc).palette_size as u32) + 1 };
            }
        }
        // In case image is not packed.
        if unsafe {
            (*enc).argb_content != VP8LEncoderARGBContent::EncoderNearLossless
                && (*enc).argb_content != VP8LEncoderARGBContent::EncoderPalette
        } {
            if !unsafe { make_input_image_copy(&mut *enc) } {
                return goto_error(&mut bw_best, params);
            }
        }

        // -------------------------------------------------------------------------
        // Apply transforms and write transform data.

        if unsafe { (*enc).use_subtract_green } != 0 {
            unsafe { apply_subtract_green(&mut *enc, (*enc).current_width, height, &mut *bw) };
        }

        if unsafe { (*enc).use_predict } != 0 {
            let percent_range = remaining_percent / 3;
            if !unsafe {
                apply_predict_filter(
                    &mut *enc,
                    (*enc).current_width,
                    height,
                    quality,
                    low_effort,
                    (*enc).use_subtract_green != 0,
                    &mut *bw,
                    percent_range,
                    &mut percent,
                    &mut predictor_transform_bits,
                )
            } {
                return goto_error(&mut bw_best, params);
            }
            remaining_percent -= percent_range;
        }

        if unsafe { (*enc).use_cross_color } != 0 {
            let percent_range = remaining_percent / 2;
            if !unsafe {
                apply_cross_color_filter(
                    &mut *enc,
                    (*enc).current_width,
                    height,
                    quality,
                    low_effort,
                    &mut *bw,
                    percent_range,
                    &mut percent,
                    &mut cross_color_transform_bits,
                )
            } {
                return goto_error(&mut bw_best, params);
            }
            remaining_percent -= percent_range;
        }

        unsafe { vp8l_put_bits(bw, (TRANSFORM_PRESENT == 0) as u32, 1) }; // No more transforms.

        // -------------------------------------------------------------------------
        // Encode and write the transformed image.
        if !unsafe {
            encode_image_internal(
                &mut *bw,
                (*enc).argb,
                &mut (*enc).hash_chain,
                &mut (*enc).refs,
                (*enc).current_width,
                height,
                quality,
                low_effort,
                &mut crunch_configs[idx as usize],
                &mut (*enc).cache_bits,
                (*enc).histo_bits,
                byte_position,
                &mut hdr_size,
                &mut data_size,
                &*picture,
                remaining_percent,
                &mut percent,
            )
        } {
            return goto_error(&mut bw_best, params);
        }

        // If we are better than what we already have.
        if unsafe { vp8l_bit_writer_num_bytes(bw) } < best_size {
            best_size = unsafe { vp8l_bit_writer_num_bytes(bw) };
            // Store the BitWriter.
            unsafe { vp8l_bit_writer_swap(bw, &mut bw_best) };
            if cfg!(not(feature = "webp_disable_stats")) {
                // Update the stats.
                if !stats.is_null() {
                    unsafe {
                        (*stats).lossless_features = 0;
                        if (*enc).use_predict != 0 {
                            (*stats).lossless_features |= 1;
                        }
                        if (*enc).use_cross_color != 0 {
                            (*stats).lossless_features |= 2;
                        }
                        if (*enc).use_subtract_green != 0 {
                            (*stats).lossless_features |= 4;
                        }
                        if (*enc).use_palette != 0 {
                            (*stats).lossless_features |= 8;
                        }
                        (*stats).histogram_bits = (*enc).histo_bits;
                        (*stats).transform_bits = predictor_transform_bits;
                        (*stats).cross_color_transform_bits = cross_color_transform_bits;
                        (*stats).cache_bits = (*enc).cache_bits;
                        (*stats).palette_size = (*enc).palette_size;
                        (*stats).lossless_size = (best_size - byte_position) as c_int;
                        (*stats).lossless_hdr_size = hdr_size;
                        (*stats).lossless_data_size = data_size;
                    }
                }
            }
        }
        // Reset the bit writer for the following iteration if any.
        if num_crunch_configs > 1 {
            unsafe { vp8l_bit_writer_reset(&bw_init, bw) };
        }
    }
    unsafe { vp8l_bit_writer_swap(&mut bw_best, bw) };

    fn goto_error(bw_best: &mut VP8LBitWriter, params: *mut StreamEncodeContext) -> c_int {
        unsafe {
            vp8l_bit_writer_wipe_out(bw_best);
        }
        // The hook should return false in case of error.
        unsafe { ((*(*params).picture).error_code == WebPEncodingError::Vp8EncOk) as c_int }
    }

    goto_error(&mut bw_best, params)
}

/// Encodes the main image stream using the supplied bit writer.
/// Returns false in case of error (stored in picture->error_code).
///
/// # Safety
/// The caller must ensure:
/// - `config` is non-null, properly aligned for `WebPConfig`, and points to a live, initialized
///   `WebPConfig` valid for reads for the duration of the call.
/// - `picture` is non-null, properly aligned for `WebPPicture`, and points to a live, initialized
///   `WebPPicture` within a single allocation valid for reads and derived from a pointer with
///   exclusive write provenance for writing `(*picture).error_code` (with no overlapping shared
///   `&WebPPicture` reference live during the call), and its ARGB plane is valid for reads for the
///   duration of the call.
/// - If `(*picture).stats` is non-null, it is properly aligned and valid for exclusive reads and
///   writes of `WebPAuxStats` for the duration of the call (non-aliasing with `config`, `picture`,
///   and `bw_main`).
/// - If `(*picture).progress_hook` is `Some`, it is safe to invoke during the call without
///   mutating or invalidating `config`, `picture`, or `bw_main`.
/// - `bw_main` is non-null, properly aligned for `VP8LBitWriter`, and points to a live,
///   initialized, exclusively accessible `VP8LBitWriter`.
#[must_use]
pub unsafe fn vp8l_encode_stream(
    config: *const WebPConfig,
    picture: *const WebPPicture,
    bw_main: *mut VP8LBitWriter,
) -> c_int {
    // SAFETY: By `# Safety`, `picture` is a live, initialized, properly aligned `WebPPicture`
    // with exclusive write provenance for `error_code`, and `config`/`picture` outlive `enc_main`.
    let enc_main = unsafe { vp8l_encoder_new(config, picture) };
    let mut enc_side = ptr::null_mut::<VP8LEncoder>();
    let mut crunch_configs: [CrunchConfig; CRUNCH_CONFIGS_MAX] =
        std::array::from_fn(|_| CrunchConfig::default());
    let mut num_crunch_configs_main = 0;
    let mut num_crunch_configs_side = 0;
    let mut red_and_blue_transformed_always_zero = 0;
    let mut worker_main = unsafe { MaybeUninit::<WebPWorker>::zeroed().assume_init() };
    let mut worker_side = unsafe { MaybeUninit::<WebPWorker>::zeroed().assume_init() };
    let mut params_main = unsafe { MaybeUninit::<StreamEncodeContext>::zeroed().assume_init() };
    let mut params_side = unsafe { MaybeUninit::<StreamEncodeContext>::zeroed().assume_init() };
    // The main thread uses picture->stats, the side thread uses stats_side.
    let mut stats_side = unsafe { MaybeUninit::<WebPAuxStats>::zeroed().assume_init() };
    let mut bw_side = MaybeUninit::<VP8LBitWriter>::zeroed();
    let mut picture_side = MaybeUninit::<WebPPicture>::zeroed();
    let worker_interface = unsafe { WebPGetWorkerInterface() };

    if enc_main.is_null() || unsafe { vp8l_bit_writer_init(bw_side.as_mut_ptr(), 0) } == 0 {
        // SAFETY: `enc_main` is either null or freshly allocated by `vp8l_encoder_new`,
        // exclusively owned, and not used again after this return.
        unsafe { vp8l_encoder_delete(enc_main) };
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory)
        };
    }
    let mut bw_side = unsafe { bw_side.assume_init() };

    // Avoid "garbage value" error from Clang's static analysis tool.
    if unsafe { webp_picture_init(picture_side.as_mut_ptr()) } == 0 {
        return goto_error(&mut bw_side, enc_main, enc_side, picture);
    }
    let mut picture_side = unsafe { picture_side.assume_init() };

    // Analyze image (entropy, num_palettes etc)
    if unsafe {
        !encoder_analyze(
            &mut *enc_main,
            &mut crunch_configs,
            &mut num_crunch_configs_main,
            &mut red_and_blue_transformed_always_zero,
        ) || !encoder_init(&mut *enc_main)
    } {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
            goto_error(&mut bw_side, enc_main, enc_side, picture)
        };
    }

    // Split the configs between the main and side threads (if any).
    if unsafe { (*config).thread_level } > 0 {
        num_crunch_configs_side = num_crunch_configs_main / 2;
        for idx in 0..num_crunch_configs_side {
            params_side.crunch_configs[idx as usize] = crunch_configs
                [(num_crunch_configs_main - num_crunch_configs_side + idx) as usize]
                .clone();
        }
        params_side.num_crunch_configs = num_crunch_configs_side as c_int;
    }
    num_crunch_configs_main -= num_crunch_configs_side;
    for idx in 0..num_crunch_configs_main {
        params_main.crunch_configs[idx as usize] = crunch_configs[idx as usize].clone();
    }
    params_main.num_crunch_configs = num_crunch_configs_main as c_int;

    // Fill in the parameters for the thread workers.
    {
        let params_size = if num_crunch_configs_side > 0 { 2 } else { 1 };
        for idx in 0..params_size {
            // Create the parameters for each worker.
            let worker = if idx == 0 { &mut worker_main } else { &mut worker_side };
            let param = if idx == 0 { &mut params_main } else { &mut params_side };
            param.config = config;
            param.red_and_blue_transformed_always_zero = red_and_blue_transformed_always_zero;
            if idx == 0 {
                param.picture = picture;
                param.stats = unsafe { (*picture).stats };
                param.bw = bw_main;
                param.enc = enc_main;
            } else {
                // Create a side picture (error_code is not thread-safe).
                if unsafe {
                    WebPPictureView(
                        picture,
                        /* left= */ 0,
                        /* top= */ 0,
                        (*picture).width,
                        (*picture).height,
                        &mut picture_side,
                    )
                } == 0
                {
                    debug_assert!(false);
                }
                picture_side.progress_hook = None; // Progress hook is not thread-safe.
                let picture_side_ptr = (&raw mut picture_side).cast_const();
                param.picture = picture_side_ptr; // No need to free a view afterwards.
                param.stats = if unsafe { (*picture).stats.is_null() } {
                    ptr::null_mut()
                } else {
                    &mut stats_side
                };
                // Create a side bit writer.
                if unsafe { vp8l_bit_writer_clone(bw_main, &mut bw_side) } == 0 {
                    return unsafe {
                        webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
                        goto_error(&mut bw_side, enc_main, enc_side, picture)
                    };
                }
                param.bw = &mut bw_side;
                // Create a side encoder.
                // SAFETY: `picture_side_ptr` is derived via `&raw mut picture_side` from the live,
                // initialized local `WebPPicture` view with exclusive write provenance for
                // `error_code` (no `&picture_side` borrow overlaps), and `config`/`picture_side`
                // outlive `enc_side`.
                enc_side = unsafe { vp8l_encoder_new(config, picture_side_ptr) };
                if enc_side.is_null() || unsafe { !encoder_init(&mut *enc_side) } {
                    return unsafe {
                        webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
                        goto_error(&mut bw_side, enc_main, enc_side, picture)
                    };
                }
                // Copy the values that were computed for the main encoder.
                unsafe {
                    (*enc_side).histo_bits = (*enc_main).histo_bits;
                    (*enc_side).predictor_transform_bits = (*enc_main).predictor_transform_bits;
                    (*enc_side).cross_color_transform_bits = (*enc_main).cross_color_transform_bits;
                    (*enc_side).palette_size = (*enc_main).palette_size;
                    memcpy(
                        (*enc_side).palette.as_mut_ptr().cast(),
                        (*enc_main).palette.as_ptr().cast(),
                        size_of_val(&(*enc_main).palette),
                    );
                    memcpy(
                        (*enc_side).palette_sorted.as_mut_ptr().cast(),
                        (*enc_main).palette_sorted.as_ptr().cast(),
                        size_of_val(&(*enc_main).palette_sorted),
                    );
                }
                param.enc = enc_side;
            }
            // Create the workers.
            unsafe {
                (*worker_interface).init.expect("init must be set")(worker);
                (*worker).data1 = param as *mut StreamEncodeContext as *mut c_void;
                (*worker).data2 = ptr::null_mut();
                (*worker).hook = Some(encode_stream_hook);
            }
        }
    }

    // Start the second thread if needed.
    if num_crunch_configs_side != 0 {
        if unsafe { (*worker_interface).reset.expect("reset must be set")(&mut worker_side) } == 0 {
            return unsafe {
                webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
                goto_error(&mut bw_side, enc_main, enc_side, picture)
            };
        }
        if cfg!(not(feature = "webp_disable_stats")) {
            // This line is here and not in the param initialization above to remove a
            // Clang static analyzer warning.
            if unsafe { !(*picture).stats.is_null() } {
                unsafe {
                    memcpy(
                        &mut stats_side as *mut WebPAuxStats as *mut c_void,
                        (*picture).stats.cast(),
                        size_of::<WebPAuxStats>(),
                    );
                }
            }
        }
        unsafe { (*worker_interface).launch.expect("launch must be set")(&mut worker_side) };
    }
    // Execute the main thread.
    let ok_main = unsafe {
        (*worker_interface).execute.expect("execute must be set")(&mut worker_main);
        let ok = (*worker_interface).sync.expect("sync must be set")(&mut worker_main);
        (*worker_interface).end.expect("end must be set")(&mut worker_main);
        ok
    };
    if num_crunch_configs_side != 0 {
        // Wait for the second thread.
        let ok_side =
            unsafe { (*worker_interface).sync.expect("sync must be set")(&mut worker_side) };
        unsafe { (*worker_interface).end.expect("end must be set")(&mut worker_side) };
        if ok_main == 0 || ok_side == 0 {
            if unsafe { (*picture).error_code == WebPEncodingError::Vp8EncOk } {
                debug_assert!(picture_side.error_code != WebPEncodingError::Vp8EncOk);
                unsafe { webp_encoding_set_error(picture, picture_side.error_code) };
            }
            return goto_error(&mut bw_side, enc_main, enc_side, picture);
        }
        if unsafe { vp8l_bit_writer_num_bytes(&bw_side) }
            < unsafe { vp8l_bit_writer_num_bytes(bw_main) }
        {
            unsafe { vp8l_bit_writer_swap(bw_main, &mut bw_side) };
            if cfg!(not(feature = "webp_disable_stats")) {
                if unsafe { !(*picture).stats.is_null() } {
                    unsafe {
                        memcpy(
                            (*picture).stats.cast(),
                            &stats_side as *const WebPAuxStats as *const c_void,
                            size_of_val(&*(*picture).stats),
                        );
                    }
                }
            }
        }
    }

    fn goto_error(
        bw_side: &mut VP8LBitWriter,
        enc_main: *mut VP8LEncoder,
        enc_side: *mut VP8LEncoder,
        picture: *const WebPPicture,
    ) -> c_int {
        unsafe {
            vp8l_bit_writer_wipe_out(bw_side);
            // SAFETY: `enc_main` and `enc_side` are each either null or exclusively owned
            // `VP8LEncoder` allocations from `vp8l_encoder_new`, freed once on exit.
            vp8l_encoder_delete(enc_main);
            vp8l_encoder_delete(enc_side);
            ((*picture).error_code == WebPEncodingError::Vp8EncOk) as c_int
        }
    }

    goto_error(&mut bw_side, enc_main, enc_side, picture)
}

/// Encodes the picture.
/// Returns 0 if config or picture is NULL or picture doesn't have valid argb
/// input.
///
/// # Safety
/// The caller must ensure:
/// - `picture` is either null (returning `0`), or properly aligned for `WebPPicture` and points to
///   a live, initialized `WebPPicture` within a single allocation valid for reads and derived from
///   a pointer with exclusive write provenance for writing `(*picture).error_code` (with no
///   overlapping `&WebPPicture` reference live during the call), and its ARGB plane (when valid)
///   is readable for the duration of the call.
/// - If `(*picture).stats` is non-null, it is properly aligned and valid for exclusive reads and
///   writes of `WebPAuxStats` for the duration of the call (non-aliasing with `config` and
///   `picture`).
/// - If `(*picture).extra_info` is non-null, it is valid for writes of at least
///   `(((*picture).width + 15) / 16) * (((*picture).height + 15) / 16)` bytes (non-aliasing with
///   `config`, `picture`, and `(*picture).stats`).
/// - If `(*picture).writer` or `(*picture).progress_hook` is `Some`, it is safe to invoke during
///   the call without mutating or invalidating `config`, `picture`, `(*picture).stats`, or
///   `(*picture).extra_info`.
/// - `config` is either null (recording `Vp8EncErrorNullParameter` and returning `0`), or properly
///   aligned and points to a live, initialized `WebPConfig` valid for reads for the call.
#[must_use]
pub unsafe fn vp8l_encode_image(config: *const WebPConfig, picture: *const WebPPicture) -> c_int {
    let mut coded_size = 0;
    let mut percent = 0;
    let mut bw = MaybeUninit::<VP8LBitWriter>::zeroed();

    if picture.is_null() {
        return 0;
    }

    // SAFETY: `picture` is non-null (checked above), properly aligned, live, and initialized with
    // no conflicting mutable borrow per `# Safety`.
    if config.is_null() || unsafe { (*picture).argb.is_null() } {
        return unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorNullParameter)
        };
    }

    // SAFETY: `picture` is non-null, properly aligned, live, and initialized with no conflicting
    // mutable borrow per `# Safety`.
    let width = unsafe { (*picture).width };
    // SAFETY: `picture` is non-null, properly aligned, live, and initialized with no conflicting
    // mutable borrow per `# Safety`.
    let height = unsafe { (*picture).height };
    // Initialize BitWriter with size corresponding to 16 bpp to photo images and
    // 8 bpp for graphical images.
    let initial_size = if unsafe { (*config).image_hint == WebPImageHint::WebPHintGraph } {
        width as size_t * height as size_t
    } else {
        width as size_t * height as size_t * 2
    };
    if unsafe { vp8l_bit_writer_init(bw.as_mut_ptr(), initial_size) } == 0 {
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
        // SAFETY: `bw` is a zero-initialized local `VP8LBitWriter` and `picture` is valid for
        // reads and exclusive `error_code` writes per `# Safety`.
        return unsafe { goto_error(bw.as_mut_ptr(), picture) };
    }
    let mut bw = unsafe { bw.assume_init() };

    if unsafe { webp_report_progress(picture, 1, &mut percent) } == 0 {
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_user_abort(&mut bw, picture) };
    }
    /// # Safety
    /// The caller must ensure:
    /// - `bw` is non-null, properly aligned for `VP8LBitWriter`, and points to a live,
    ///   initialized, exclusively accessible `VP8LBitWriter` valid for `vp8l_bit_writer_wipe_out`.
    /// - `picture` is non-null, properly aligned for `WebPPicture`, and points to a live,
    ///   initialized `WebPPicture` valid for reads and derived from a pointer with exclusive write
    ///   provenance for writing `(*picture).error_code` (with no overlapping `&WebPPicture` live).
    unsafe fn goto_user_abort(bw: *mut VP8LBitWriter, picture: *const WebPPicture) -> c_int {
        // SAFETY: `picture` is valid for reading and writing `error_code` per `# Safety`.
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorUserAbort);
        }
        // SAFETY: `bw` and `picture` satisfy `goto_error`'s `# Safety` preconditions.
        unsafe { goto_error(bw, picture) }
    }
    // Reset stats (for pure lossless coding)
    // SAFETY: `picture` is non-null, properly aligned, live, and initialized with no conflicting
    // mutable borrow per `# Safety`.
    let stats_ptr = unsafe { (*picture).stats };
    if !stats_ptr.is_null() {
        unsafe {
            memset(stats_ptr.cast(), 0, size_of::<WebPAuxStats>());
        }
        // SAFETY: `stats_ptr` is non-null (checked above), zero-initialized by `memset` above,
        // and valid for exclusive writes to `WebPAuxStats` per `# Safety`.
        let stats = unsafe { &mut *stats_ptr };
        stats.psnr[0] = 99.;
        stats.psnr[1] = 99.;
        stats.psnr[2] = 99.;
        stats.psnr[3] = 99.;
        stats.psnr[4] = 99.;
    }

    // Write image size.
    // SAFETY: `picture` is non-null, properly aligned, live, and initialized per `# Safety`;
    // `write_image_size` only reads `width`/`height` without mutating `picture`, and the temporary
    // shared borrow ends on return.
    if !write_image_size(unsafe { &*picture }, &mut bw) {
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_error(&mut bw, picture) };
    }

    let has_alpha = WebPPictureHasTransparency(picture);
    // Write the non-trivial Alpha flag and lossless version.
    if !write_real_alpha_and_version(&mut bw, has_alpha) {
        unsafe {
            webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
        }
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_error(&mut bw, picture) };
    }

    if unsafe { webp_report_progress(picture, 2, &mut percent) } == 0 {
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_user_abort(&mut bw, picture) };
    }

    // Encode main image stream.
    // SAFETY: `config` and `picture` are non-null, valid, and `picture` retains the caller's
    // raw pointer write provenance for `error_code` (no `&WebPPicture` borrow is live), and
    // `&mut bw` is a live, initialized, exclusively borrowed `VP8LBitWriter`.
    if unsafe { vp8l_encode_stream(config, picture, &mut bw) } == 0 {
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_error(&mut bw, picture) };
    }

    if unsafe { webp_report_progress(picture, 99, &mut percent) } == 0 {
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_user_abort(&mut bw, picture) };
    }

    // Finish the RIFF chunk.
    // SAFETY: `picture` is non-null, properly aligned, live, and initialized with exclusive write
    // provenance for `error_code` (no `&WebPPicture` borrow is live), `(*picture).writer` is valid
    // per `# Safety`, and `bw` is an initialized `VP8LBitWriter`.
    if unsafe { !write_image(picture, &mut bw, &mut coded_size) } {
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_error(&mut bw, picture) };
    }

    if unsafe { webp_report_progress(picture, 100, &mut percent) } == 0 {
        // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
        return unsafe { goto_user_abort(&mut bw, picture) };
    }

    if cfg!(not(feature = "webp_disable_stats")) {
        // Save size.
        // SAFETY: `picture` is non-null, properly aligned, live, and initialized with no
        // conflicting mutable borrow per `# Safety`.
        let stats_ptr = unsafe { (*picture).stats };
        if !stats_ptr.is_null() {
            unsafe {
                (*stats_ptr).coded_size += coded_size as c_int;
                (*stats_ptr).lossless_size = coded_size as c_int;
            }
        }
    }

    // SAFETY: `picture` is non-null, properly aligned, live, and initialized with no conflicting
    // mutable borrow per `# Safety`.
    let extra_info = unsafe { (*picture).extra_info };
    if !extra_info.is_null() {
        let mb_w = (width + 15) >> 4;
        let mb_h = (height + 15) >> 4;
        unsafe {
            memset(extra_info.cast(), 0, mb_w as usize * mb_h as usize * size_of::<u8>());
        }
    }

    // TODO: b/425837989 - To be replaced with RAII
    /// # Safety
    /// The caller must ensure:
    /// - `bw` is non-null, properly aligned for `VP8LBitWriter`, and points to a live,
    ///   initialized, exclusively accessible `VP8LBitWriter` valid for reading `error` and for
    ///   `vp8l_bit_writer_wipe_out`.
    /// - `picture` is non-null, properly aligned for `WebPPicture`, and points to a live,
    ///   initialized `WebPPicture` valid for reads and derived from a pointer with exclusive write
    ///   provenance for writing `(*picture).error_code` (with no overlapping `&WebPPicture` live).
    unsafe fn goto_error(bw: *mut VP8LBitWriter, picture: *const WebPPicture) -> c_int {
        // SAFETY: `bw` is non-null, properly aligned, live, and initialized per `# Safety`.
        if unsafe { (*bw).error != 0 } {
            // SAFETY: `picture` is valid for reading and writing `error_code` per `# Safety`.
            unsafe {
                webp_encoding_set_error(picture, WebPEncodingError::Vp8EncErrorOutOfMemory);
            }
        }
        // SAFETY: `bw` is valid and exclusively accessible for `vp8l_bit_writer_wipe_out` per
        // `# Safety`.
        unsafe {
            vp8l_bit_writer_wipe_out(bw);
        }
        // SAFETY: `picture` is non-null, properly aligned, live, and initialized per `# Safety`.
        unsafe { ((*picture).error_code == WebPEncodingError::Vp8EncOk) as c_int }
    }
    // SAFETY: `bw` is an initialized local `VP8LBitWriter` and `picture` satisfies `# Safety`.
    unsafe { goto_error(&mut bw, picture) }
}
//------------------------------------------------------------------------------
