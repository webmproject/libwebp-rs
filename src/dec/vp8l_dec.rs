// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! main entry for the decoder

use crate::dec::{
    get_alpha_window_row_offset, webp_io_init_from_options, webp_shift_alpha_window, ALPHDecoder,
    VP8Io, VP8LDecodeState, VP8LDecoder, VP8LMetadata, VP8LTransform, WebPDecParams,
    NUM_ARGB_CACHE_ROWS,
};
use crate::dsp::{
    vp8l_color_index_inverse_transform_alpha, vp8l_sub_sample_size, VP8LConvertFromBGRA,
    VP8LDspInit, VP8LInverseTransform, WebPConvertARGBToUV, WebPConvertARGBToY, WebPExtractAlpha,
    WebPExtractGreen, WebPFilterType, WebPHasAlpha32b, WebPImportYUVAFromRGBA,
    WebPImportYUVAFromRGBALastLine, WebPInitAlphaProcessing, WebPInitConvertARGBToYUV,
    WebPMultARGBRow, WebPMultARGBRows, WebPRescalerExportRow, WebPUnfilters,
};
use crate::utils::{
    try_vec_filled, vp8l_build_huffman_table, vp8l_color_cache_clear, vp8l_color_cache_copy,
    vp8l_color_cache_init, vp8l_color_cache_insert, vp8l_color_cache_lookup, vp8l_fill_bit_window,
    vp8l_htree_groups_free, vp8l_htree_groups_new, vp8l_huffman_tables_allocate,
    vp8l_huffman_tables_deallocate, vp8l_huffman_tables_ensure_capacity, vp8l_init_bit_reader,
    vp8l_is_end_of_stream, vp8l_prefetch_bits, vp8l_read_bits, vp8l_set_bit_pos, webp_align,
    webp_is_aligned, webp_rescale_needed_lines, webp_rescaler_has_pending_output,
    webp_rescaler_init, HTreeGroup, HuffmanCode, HuffmanCode32, HuffmanTables, RescalerT,
    VP8LBitReader, VP8LColorCache, WebPRescaler, WebPRescalerImport, WebPRescalerWorkSize,
    HUFFMAN_PACKED_BITS, HUFFMAN_PACKED_TABLE_SIZE, HUFFMAN_TABLE_BITS, HUFFMAN_TABLE_MASK,
    LENGTHS_TABLE_BITS, LENGTHS_TABLE_MASK, VP8L_LBITS, WEBP_ALIGN_CST,
};
use crate::utils::{WebPSafeFree, WebPSafeMalloc};
use crate::webp::decode::{
    webp_is_alpha_mode, webp_is_premultiplied_mode, webp_is_rgb_mode, VP8StatusCode, WebPDecBuffer,
    WebPYUVABuffer, WebpCspMode,
};
use crate::webp::format_constants::{
    VP8LImageTransformType, DEFAULT_CODE_LENGTH, HUFFMAN_CODES_PER_META_CODE, LZ77_WINDOW_SIZE,
    MAX_CACHE_BITS, MAX_LENGTH, MIN_HUFFMAN_BITS, MIN_TRANSFORM_BITS, NUM_DISTANCE_CODES,
    NUM_HUFFMAN_BITS, NUM_LENGTH_CODES, NUM_LITERAL_CODES, NUM_TRANSFORMS, NUM_TRANSFORM_BITS,
    VP8L_FRAME_HEADER_SIZE, VP8L_IMAGE_SIZE_BITS, VP8L_MAGIC_BYTE, VP8L_VERSION_BITS,
};
use libc::{c_int, c_void, memcpy, memmove, ptrdiff_t, size_t};
use std::cell::UnsafeCell;
use std::mem::{size_of, MaybeUninit};
use std::ptr;

const CODE_LENGTH_LITERALS: c_int = 16;
const CODE_LENGTH_REPEAT_CODE: c_int = 16;
const CODE_LENGTH_EXTRA_BITS: [u8; 3] = [2, 3, 7];
const CODE_LENGTH_REPEAT_OFFSETS: [u8; 3] = [3, 3, 11];

/// -----------------------------------------------------------------------------
///  Five Huffman codes are used at each meta code:
///  1. green + length prefix codes + color cache codes,
///  2. alpha,
///  3. red,
///  4. blue, and,
///  5. distance prefix codes.
#[repr(C)]
enum HuffIndex {
    GREEN = 0,
    RED = 1,
    BLUE = 2,
    ALPHA = 3,
    DIST = 4,
}

const ALPHABET_SIZE: [u16; HUFFMAN_CODES_PER_META_CODE] = [
    NUM_LITERAL_CODES + NUM_LENGTH_CODES as u16,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_DISTANCE_CODES as u16,
];

const LITERAL_MAP: [u8; HUFFMAN_CODES_PER_META_CODE] = [0, 1, 1, 1, 0];

const NUM_CODE_LENGTH_CODES: usize = 19;
const CODE_LENGTH_CODE_ORDER: [u8; NUM_CODE_LENGTH_CODES] =
    [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const CODE_TO_PLANE_CODES: usize = 120;
const CODE_TO_PLANE: [u8; CODE_TO_PLANE_CODES] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39,
    0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a,
    0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d,
    0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e, 0x66, 0x6a, 0x22, 0x2e,
    0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e,
    0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72,
    0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
];

/// Memory needed for lookup tables of one Huffman tree group. Red, blue, alpha
/// and distance alphabets are constant (256 for red, blue and alpha, 40 for
/// distance) and lookup table sizes for them in worst case are 630 and 410
/// respectively. Size of green alphabet depends on color cache size and is equal
/// to 256 (green component values) + 24 (length prefix values)
/// + color_cache_size (between 0 and 2048).
/// All values computed for 8-bit first level lookup with Mark Adler's tool:
/// https://github.com/madler/zlib/blob/v1.2.5/examples/enough.c
const FIXED_TABLE_SIZE: u16 = 630 * 3 + 410;
const TABLE_SIZE: [u16; 12] = [
    FIXED_TABLE_SIZE + 654,
    FIXED_TABLE_SIZE + 656,
    FIXED_TABLE_SIZE + 658,
    FIXED_TABLE_SIZE + 662,
    FIXED_TABLE_SIZE + 670,
    FIXED_TABLE_SIZE + 686,
    FIXED_TABLE_SIZE + 718,
    FIXED_TABLE_SIZE + 782,
    FIXED_TABLE_SIZE + 912,
    FIXED_TABLE_SIZE + 1168,
    FIXED_TABLE_SIZE + 1680,
    FIXED_TABLE_SIZE + 2704,
];

/// Sets `(*dec).status` through a raw pointer without forming `&mut *dec`,
/// avoiding aliasing UB when callers hold `&mut` to disjoint fields.
///
/// # Safety
///
/// `dec` must be non-null and point to a valid `VP8LDecoder` whose `status`
/// field is not concurrently aliased.
unsafe fn vp8l_set_error(dec: *mut VP8LDecoder, error: VP8StatusCode) -> c_int {
    // The oldest error reported takes precedence over the new one.
    unsafe {
        if (*dec).status == VP8StatusCode::Vp8StatusOk
            || (*dec).status == VP8StatusCode::Vp8StatusSuspended
        {
            (*dec).status = error;
        }
    }
    0
}

//------------------------------------------------------------------------------

/// Returns true if the next byte(s) in data is a VP8L signature.
#[must_use]
pub unsafe fn vp8l_check_signature(data: *const u8, size: size_t) -> c_int {
    unsafe {
        (size >= VP8L_FRAME_HEADER_SIZE
            && *data == VP8L_MAGIC_BYTE
            && (*data.add(4) >> 5) == 0) /* version */ as c_int
    }
}

#[must_use]
fn read_image_info(
    br: &mut VP8LBitReader,
    width: &mut c_int,
    height: &mut c_int,
    has_alpha: &mut c_int,
) -> bool {
    unsafe {
        if (vp8l_read_bits(br, 8) != VP8L_MAGIC_BYTE as u32) {
            return false;
        }
        *width = vp8l_read_bits(br, VP8L_IMAGE_SIZE_BITS) as c_int + 1;
        *height = vp8l_read_bits(br, VP8L_IMAGE_SIZE_BITS) as c_int + 1;
        *has_alpha = vp8l_read_bits(br, 1) as c_int;
        if (vp8l_read_bits(br, VP8L_VERSION_BITS) != 0) {
            return false;
        }
    }
    br.eos == 0
}

/// Validates the VP8L data-header and retrieves basic header information viz
/// width, height and alpha. Returns 0 in case of formatting error.
/// width/height/has_alpha can be passed NULL.
#[must_use]
pub unsafe fn vp8l_get_info(
    data: *const u8,
    data_size: size_t, // data available so far
    width: *mut c_int,
    height: *mut c_int,
    has_alpha: *mut c_int,
) -> c_int {
    unsafe {
        if data.is_null() || data_size < VP8L_FRAME_HEADER_SIZE {
            return 0; // not enough data
        } else if vp8l_check_signature(data, data_size) == 0 {
            return 0; // bad signature
        } else {
            let (mut w, mut h, mut a) = (0, 0, 0);
            let mut br = std::mem::MaybeUninit::uninit();
            vp8l_init_bit_reader(br.as_mut_ptr(), data, data_size);
            let mut br = br.assume_init();
            if (!read_image_info(&mut br, &mut w, &mut h, &mut a)) {
                return 0;
            }
            if !width.is_null() {
                *width = w;
            }
            if !height.is_null() {
                *height = h;
            }
            if !has_alpha.is_null() {
                *has_alpha = a;
            }
            return 1;
        }
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
fn get_copy_distance(distance_symbol: c_int, br: &mut VP8LBitReader) -> c_int {
    if distance_symbol < 4 {
        return distance_symbol + 1;
    }
    let extra_bits = (distance_symbol - 2) >> 1;
    let offset = (2 + (distance_symbol & 1)) << extra_bits;
    offset + unsafe { vp8l_read_bits(br, extra_bits) } as c_int + 1
}

fn get_copy_length(length_symbol: c_int, br: &mut VP8LBitReader) -> c_int {
    // Length and distance prefixes are encoded the same way.
    get_copy_distance(length_symbol, br)
}

#[inline(always)]
fn plane_code_to_distance(xsize: c_int, plane_code: c_int) -> c_int {
    if plane_code > CODE_TO_PLANE_CODES as c_int {
        plane_code - CODE_TO_PLANE_CODES as c_int
    } else {
        let dist_code = CODE_TO_PLANE[plane_code as usize - 1] as c_int;
        let yoffset = dist_code >> 4;
        let xoffset = 8 - (dist_code & 0xf);
        let dist = yoffset * xsize + xoffset;
        if dist >= 1 {
            dist
        } else {
            // dist<1 can happen if xsize is very small
            1
        }
    }
}

//------------------------------------------------------------------------------
/// Decodes the next Huffman code from bit-stream.
/// VP8LFillBitWindow(br) needs to be called at minimum every second call
/// to ReadSymbol, in order to pre-fetch enough bits.
#[inline(always)]
unsafe fn read_symbol(
    table: *const HuffmanCode,
    /* WEBP_RESTRICT */ br: &mut VP8LBitReader,
) -> c_int {
    unsafe {
        // Prefetch 32 bits once (max Huffman code length is 15 bits).
        let val = vp8l_prefetch_bits(br);
        let mut table = table.add((val & HUFFMAN_TABLE_MASK as u32) as usize);
        let mut nbits = (*table).bits as c_int;
        let mut sym = (*table).value as c_int;
        if nbits > HUFFMAN_TABLE_BITS as c_int {
            // 2nd-level subtable lookup for codes > 8 bits: 'sym' is the subtable
            // offset, and 'nbits - 8' is the subtable's index width. Reuse 'val >> 8'
            // instead of advancing br->bit_pos and calling VP8LPrefetchBits(br) twice.
            vp8l_set_bit_pos(br, br.bit_pos + HUFFMAN_TABLE_BITS as c_int);
            table = table.add(
                sym as usize
                    + ((val >> HUFFMAN_TABLE_BITS)
                        & ((1 << (nbits - HUFFMAN_TABLE_BITS as c_int)) - 1))
                        as usize,
            );
            nbits = (*table).bits as c_int;
            sym = (*table).value as c_int;
        }
        vp8l_set_bit_pos(br, br.bit_pos + nbits);
        sym
    }
}

/// Reads packed symbol depending on GREEN channel
const BITS_SPECIAL_MARKER: c_int = 0x100; // something large enough (and a bit-mask)
const PACKED_NON_LITERAL_CODE: c_int = 0; // must be < NUM_LITERAL_CODES

/// # Safety
/// `group.packed_table` must be non-null and point to `HUFFMAN_PACKED_TABLE_SIZE`
/// initialized `HuffmanCode32` entries.
#[inline(always)]
unsafe fn read_packed_symbols(
    group: &HTreeGroup,
    /* WEBP_RESTRICT */ br: &mut VP8LBitReader,
    /* WEBP_RESTRICT */ dst: &mut u32,
) -> c_int {
    let val = vp8l_prefetch_bits(br) & (HUFFMAN_PACKED_TABLE_SIZE - 1) as u32;
    debug_assert!(!group.packed_table.is_null());
    // SAFETY: Caller guarantees `group.packed_table` is non-null and points to
    // `HUFFMAN_PACKED_TABLE_SIZE` initialized `HuffmanCode32` entries, and
    // `val < HUFFMAN_PACKED_TABLE_SIZE`.
    let code = unsafe { &*group.packed_table.add(val as usize) };
    if code.bits < BITS_SPECIAL_MARKER {
        vp8l_set_bit_pos(br, br.bit_pos + code.bits);
        *dst = code.value;
        PACKED_NON_LITERAL_CODE
    } else {
        vp8l_set_bit_pos(br, br.bit_pos + code.bits - BITS_SPECIAL_MARKER);
        debug_assert!(code.value >= NUM_LITERAL_CODES as u32);
        code.value as c_int
    }
}

fn accumulate_h_code(hcode: HuffmanCode, shift: c_int, huff: &mut HuffmanCode32) -> c_int {
    huff.bits += hcode.bits as c_int;
    huff.value |= (hcode.value as u32) << shift;
    debug_assert!(huff.bits <= HUFFMAN_TABLE_BITS as c_int);
    hcode.bits as c_int
}

/// Populates `htree_group.packed_table` from the first `HUFFMAN_PACKED_TABLE_SIZE`
/// entries of the GREEN, RED, BLUE, and ALPHA lookup tables.
///
/// # Safety
///
/// - `huffman_tables` must be non-null, aligned, and point to a valid `HuffmanTables`
///   initialized by `vp8l_huffman_tables_allocate` (with `curr_segment` non-null and valid,
///   and no active `&` or `&mut` reference aliasing `huffman_tables` or its segments).
/// - Each of `htree_group.htrees[GREEN..=ALPHA]` must be non-null, aligned, and
///   point to at least `HUFFMAN_PACKED_TABLE_SIZE` initialized `HuffmanCode`
///   entries disjoint from `huffman_tables`'s remaining unused capacity.
#[must_use]
unsafe fn build_packed_table(
    htree_group: &mut HTreeGroup,
    huffman_tables: *mut HuffmanTables,
) -> bool {
    let total_size = (HUFFMAN_PACKED_TABLE_SIZE * size_of::<HuffmanCode32>()
        / size_of::<HuffmanCode>()) as c_int;
    // SAFETY: Caller guarantees `huffman_tables` is valid and non-aliasing with a valid
    // `curr_segment`; `total_size >= 0`.
    if unsafe { vp8l_huffman_tables_ensure_capacity(total_size, huffman_tables) } == 0 {
        return false;
    }
    // SAFETY: `vp8l_huffman_tables_ensure_capacity` succeeded, guaranteeing `curr_segment`
    // is non-null and points to a live `HuffmanTableSegment` with no `&mut` aliasing `root`.
    let curr_seg = unsafe { (*huffman_tables).curr_segment };
    // SAFETY: `curr_seg` is a live `HuffmanTableSegment` pointer.
    let curr_table = unsafe { (*curr_seg).curr_table };
    let packed_ptr = curr_table.cast::<HuffmanCode32>();
    if packed_ptr.is_null() || !packed_ptr.is_aligned() {
        return false;
    }
    htree_group.packed_table = packed_ptr;
    // SAFETY: `vp8l_huffman_tables_ensure_capacity` ensured >= `total_size` elements remain.
    let next_table = unsafe { curr_table.add(total_size as usize) };
    // SAFETY: `curr_seg` is a live `HuffmanTableSegment` pointer with no `&mut` aliasing `root`.
    unsafe { (*curr_seg).curr_table = next_table };

    // SAFETY: `packed_ptr` is non-null, aligned, and points to `HUFFMAN_PACKED_TABLE_SIZE` slots.
    let packed = unsafe {
        std::slice::from_raw_parts_mut(
            packed_ptr.cast::<MaybeUninit<HuffmanCode32>>(),
            HUFFMAN_PACKED_TABLE_SIZE,
        )
    };
    // SAFETY: Caller guarantees `htrees[GREEN..=ALPHA]` are non-null, aligned, disjoint from
    // `packed`, and each hold >= `HUFFMAN_PACKED_TABLE_SIZE` initialized `HuffmanCode` entries.
    let [green, red, blue, alpha] =
        [HuffIndex::GREEN, HuffIndex::RED, HuffIndex::BLUE, HuffIndex::ALPHA].map(|idx| unsafe {
            std::slice::from_raw_parts(htree_group.htrees[idx as usize], HUFFMAN_PACKED_TABLE_SIZE)
        });

    for (code, (slot, &hcode)) in packed.iter_mut().zip(green.iter()).enumerate() {
        let mut bits = code;
        if hcode.value >= NUM_LITERAL_CODES {
            slot.write(HuffmanCode32 {
                bits: hcode.bits as c_int + BITS_SPECIAL_MARKER,
                value: hcode.value as u32,
            });
        } else {
            let mut huff = HuffmanCode32 { bits: 0, value: 0 };
            bits >>= accumulate_h_code(hcode, 8, &mut huff);
            bits >>= accumulate_h_code(red[bits], 16, &mut huff);
            bits >>= accumulate_h_code(blue[bits], 0, &mut huff);
            let _ = accumulate_h_code(alpha[bits], 24, &mut huff);
            slot.write(huff);
        }
    }
    true
}

struct HuffmanTablesGuard(UnsafeCell<HuffmanTables>);

impl Drop for HuffmanTablesGuard {
    fn drop(&mut self) {
        vp8l_huffman_tables_deallocate(self.0.get());
    }
}

/// Reads Huffman-coded code lengths from `br` into `code_lengths`.
///
/// # Safety
///
/// - `br` must be an initialized `VP8LBitReader` (`br.buf` non-null and valid for reads
///   of `br.len` bytes with `br.pos <= br.len`, and `br.bit_pos >= 0`).
unsafe fn read_huffman_code_lengths(
    br: &mut VP8LBitReader,
    code_length_code_lengths: &[c_int; NUM_CODE_LENGTH_CODES],
    code_lengths: &mut [c_int],
) -> Result<(), VP8StatusCode> {
    const LENGTHS_ROOT_SIZE: usize = 1 << LENGTHS_TABLE_BITS;
    let num_symbols = code_lengths.len();
    let mut prev_code_len = DEFAULT_CODE_LENGTH as c_int;
    let tables = HuffmanTablesGuard(UnsafeCell::new(HuffmanTables::default()));
    let tables_ptr = tables.0.get();

    if vp8l_huffman_tables_allocate(LENGTHS_ROOT_SIZE as c_int, tables_ptr) == 0 {
        return Err(VP8StatusCode::Vp8StatusOutOfMemory);
    }
    let size = vp8l_build_huffman_table(
        tables_ptr,
        LENGTHS_TABLE_BITS as c_int,
        code_length_code_lengths.as_ptr(),
        code_length_code_lengths.len() as c_int,
    );
    if size < 0 {
        return Err(VP8StatusCode::Vp8StatusOutOfMemory);
    }
    if size == 0 {
        return Err(VP8StatusCode::Vp8StatusBitstreamError);
    }
    // SAFETY: `vp8l_build_huffman_table` succeeded (`size > 0`), so `curr_segment` is non-null
    // and points to a live `HuffmanTableSegment` with no `&mut` aliasing `root`.
    let curr_seg = unsafe { (*tables_ptr).curr_segment };
    // SAFETY: `curr_seg` points to an allocated segment whose `start` buffer is valid for
    // `LENGTHS_ROOT_SIZE` initialized `HuffmanCode` entries until `tables` drops.
    let lengths_start = unsafe { (*curr_seg).start };
    // SAFETY: `lengths_start` holds >= `LENGTHS_ROOT_SIZE` initialized `HuffmanCode` entries
    // for the lifetime of `tables` (which outlives `lengths_table`).
    let lengths_table = unsafe { std::slice::from_raw_parts(lengths_start, LENGTHS_ROOT_SIZE) };

    // use length
    // SAFETY: `br` is an initialized `VP8LBitReader` (`br.buf` valid for `br.len` bytes).
    let mut max_symbol = if unsafe { vp8l_read_bits(br, 1) } != 0 {
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        let length_nbits = 2 + 2 * unsafe { vp8l_read_bits(br, 3) };
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        let max_sym = 2 + unsafe { vp8l_read_bits(br, length_nbits as c_int) } as usize;
        if max_sym > num_symbols {
            return Err(VP8StatusCode::Vp8StatusBitstreamError);
        }
        max_sym
    } else {
        num_symbols
    };

    let mut symbol: usize = 0;
    while symbol < num_symbols {
        if max_symbol == 0 {
            break;
        }
        max_symbol -= 1;
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        unsafe { vp8l_fill_bit_window(br) };
        let p = lengths_table[(vp8l_prefetch_bits(br) & LENGTHS_TABLE_MASK) as usize];
        vp8l_set_bit_pos(br, br.bit_pos + p.bits as c_int);
        let code_len = p.value as c_int;
        if code_len < CODE_LENGTH_LITERALS {
            code_lengths[symbol] = code_len;
            symbol += 1;
            if code_len != 0 {
                prev_code_len = code_len;
            }
        } else {
            let use_prev = code_len == CODE_LENGTH_REPEAT_CODE;
            let slot = (code_len - CODE_LENGTH_LITERALS) as usize;
            let Some(&extra_bits) = CODE_LENGTH_EXTRA_BITS.get(slot) else {
                return Err(VP8StatusCode::Vp8StatusBitstreamError);
            };
            let repeat_offset = CODE_LENGTH_REPEAT_OFFSETS[slot];
            // SAFETY: `br` is an initialized `VP8LBitReader`.
            let repeat = unsafe { vp8l_read_bits(br, extra_bits as c_int) } as usize
                + repeat_offset as usize;
            if repeat > num_symbols - symbol {
                return Err(VP8StatusCode::Vp8StatusBitstreamError);
            }
            let length = if use_prev { prev_code_len } else { 0 };
            code_lengths[symbol..symbol + repeat].fill(length);
            symbol += repeat;
        }
    }
    Ok(())
}

/// `code_lengths` is a pre-allocated temporary buffer used for creating a Huffman tree.
/// Its length must be at least `max(alphabet_size, 256)`.
///
/// # Safety
///
/// - `br` must be an initialized `VP8LBitReader` (`br.buf` non-null and valid for reads
///   of `br.len` bytes with `br.pos <= br.len`, and `br.bit_pos >= 0`).
/// - `table` must either be null or point to a valid `HuffmanTables` initialized by
///   `vp8l_huffman_tables_allocate` (with `curr_segment` non-null and valid, and no
///   active `&` or `&mut` reference aliasing `table` or its segments).
unsafe fn read_huffman_code(
    alphabet_size: c_int,
    br: &mut VP8LBitReader,
    code_lengths: &mut [c_int],
    table: *mut HuffmanTables,
) -> Result<c_int, VP8StatusCode> {
    let Ok(alphabet_len) = usize::try_from(alphabet_size) else {
        return Err(VP8StatusCode::Vp8StatusBitstreamError);
    };
    let Some(target_lengths) = code_lengths.get_mut(..alphabet_len) else {
        return Err(VP8StatusCode::Vp8StatusBitstreamError);
    };
    target_lengths.fill(0);

    // SAFETY: `br` is an initialized `VP8LBitReader` (`br.buf` valid for `br.len` bytes).
    if unsafe { vp8l_read_bits(br, 1) } != 0 {
        // Read symbols, codes & code lengths directly.
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        let num_symbols = unsafe { vp8l_read_bits(br, 1) } + 1;
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        let first_symbol_len_code = unsafe { vp8l_read_bits(br, 1) };
        // The first code is either 1 bit or 8 bit code.
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        let mut symbol =
            unsafe { vp8l_read_bits(br, if first_symbol_len_code == 0 { 1 } else { 8 }) };
        // 'symbol' can exceed 'alphabet_size', but not `code_lengths.len()`.
        let Some(slot) = code_lengths.get_mut(symbol as usize) else {
            return Err(VP8StatusCode::Vp8StatusBitstreamError);
        };
        *slot = 1;
        // The second code (if present), is always 8 bits long.
        if num_symbols == 2 {
            // SAFETY: `br` is an initialized `VP8LBitReader`.
            symbol = unsafe { vp8l_read_bits(br, 8) };
            let Some(slot) = code_lengths.get_mut(symbol as usize) else {
                return Err(VP8StatusCode::Vp8StatusBitstreamError);
            };
            *slot = 1;
        }
    } else {
        // Decode Huffman-coded code lengths.
        let mut code_length_code_lengths = [0 as c_int; NUM_CODE_LENGTH_CODES];
        // SAFETY: `br` is an initialized `VP8LBitReader`.
        let num_codes = unsafe { vp8l_read_bits(br, 4) } as usize + 4;
        let Some(order_slice) = CODE_LENGTH_CODE_ORDER.get(..num_codes) else {
            return Err(VP8StatusCode::Vp8StatusBitstreamError);
        };
        for &order in order_slice {
            // SAFETY: `br` is an initialized `VP8LBitReader`.
            code_length_code_lengths[order as usize] = unsafe { vp8l_read_bits(br, 3) } as c_int;
        }
        // SAFETY: Caller guarantees `br` satisfies `read_huffman_code_lengths` preconditions.
        unsafe {
            read_huffman_code_lengths(
                br,
                &code_length_code_lengths,
                &mut code_lengths[..alphabet_len],
            )
        }?;
    }

    if br.eos != 0 {
        return Err(VP8StatusCode::Vp8StatusBitstreamError);
    }
    let size = vp8l_build_huffman_table(
        table,
        HUFFMAN_TABLE_BITS as c_int,
        code_lengths.as_ptr(),
        alphabet_size,
    );
    if size < 0 {
        Err(VP8StatusCode::Vp8StatusOutOfMemory)
    } else if size == 0 {
        Err(VP8StatusCode::Vp8StatusBitstreamError)
    } else {
        Ok(size)
    }
}

/// Reads Huffman codes and optional meta-Huffman image from `(*dec).br` into `(*dec).hdr`.
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a valid initialized `VP8LDecoder` with valid
///   `(*dec).br` and `(*dec).hdr` (with `(*dec).hdr.huffman_tables` zero-initialized), and no
///   active `&` or `&mut` references aliasing `dec`, `(*dec).br`, `(*dec).hdr`, or
///   `(*dec).hdr.huffman_tables` across recursive calls.
#[must_use]
unsafe fn read_huffman_codes(
    dec: *mut VP8LDecoder,
    xsize: c_int,
    ysize: c_int,
    color_cache_bits: c_int,
    allow_recursion: c_int,
) -> c_int {
    // SAFETY: Caller guarantees `dec` is non-null and valid with no aliasing `&`/`&mut`
    // references to `dec`, `(*dec).br`, or `(*dec).hdr` across recursive calls.
    let br: *mut VP8LBitReader = unsafe { &raw mut (*dec).br };
    // SAFETY: Same caller non-aliasing guarantee on `(*dec).hdr`.
    let hdr: *mut VP8LMetadata = unsafe { &raw mut (*dec).hdr };
    let mut huffman_image: *mut u32 = ptr::null_mut();
    let mut htree_groups: *mut HTreeGroup = ptr::null_mut();
    // SAFETY: Same caller non-aliasing guarantee on `(*hdr).huffman_tables`.
    let huffman_tables: *mut HuffmanTables = unsafe { &raw mut (*hdr).huffman_tables };
    let mut num_htree_groups = 1 as c_int;
    let mut num_htree_groups_max = 1 as c_int;
    let mut mapping: Option<Vec<c_int>> = None;
    let mut ok = 0 as c_int;

    // Check the table has been 0 initialized (through InitMetadata).
    // SAFETY: Caller guarantees `(*dec).hdr` (and thus `huffman_tables`) is valid and unaliased.
    debug_assert!(unsafe { (*huffman_tables).root.start }.is_null());
    // SAFETY: Same non-aliasing guarantee on `huffman_tables`.
    debug_assert!(unsafe { (*huffman_tables).curr_segment }.is_null());

    // SAFETY: `br` points to initialized `(*dec).br` with no aliasing references.
    if allow_recursion != 0 && unsafe { vp8l_read_bits(br, 1) } != 0 {
        // use meta Huffman codes.
        // SAFETY: `br` points to initialized `(*dec).br` with no aliasing references.
        let huffman_precision =
            MIN_HUFFMAN_BITS + unsafe { vp8l_read_bits(br, NUM_HUFFMAN_BITS) } as c_int;
        let huffman_xsize = vp8l_sub_sample_size(xsize as u32, huffman_precision as u32);
        let huffman_ysize = vp8l_sub_sample_size(ysize as u32, huffman_precision as u32);
        let huffman_pixs = huffman_xsize * huffman_ysize;
        // SAFETY: Caller guarantees `dec` and `(*dec).hdr` satisfy `decode_image_stream`'s
        // non-aliasing preconditions across recursive calls; `&mut huffman_image` is exclusive.
        if unsafe {
            decode_image_stream(
                huffman_xsize as c_int,
                huffman_ysize as c_int,
                /* is_level0= */ 0,
                dec,
                &mut huffman_image,
            )
        } == 0
        {
            return goto_error(huffman_image, huffman_tables, htree_groups, ok);
        }
        // SAFETY: `hdr` points to valid `(*dec).hdr` with no aliasing references after recursion.
        unsafe { (*hdr).huffman_subsample_bits = huffman_precision };
        for i in 0..huffman_pixs {
            // The huffman data is stored in red and green bytes.
            // SAFETY: `decode_image_stream` allocated `huffman_image` for `huffman_pixs` u32s.
            let group = unsafe { (*huffman_image.add(i as usize) >> 8) & 0xffff };
            // SAFETY: Same valid allocation bounds for `huffman_image`.
            unsafe { *huffman_image.add(i as usize) = group };
            if group as c_int >= num_htree_groups_max {
                num_htree_groups_max = group as c_int + 1;
            }
        }
        // Check the validity of num_htree_groups_max. If it seems too big, use a
        // smaller value for later. This will prevent big memory allocations to end
        // up with a bad bitstream anyway.
        // The value of 200 is arbitrary but the encoder of the current code usually
        // does not go above that value. We also know that num_htree_groups_max is
        // smaller than (1 << 16) and should be smaller than the number of pixels in
        // the Huffman image (though the format allows it to be bigger).
        if (num_htree_groups_max > 200 || num_htree_groups_max > huffman_pixs as c_int) {
            // Create a mapping from the used indices to the minimal set of used
            // values [0, num_htree_groups)
            // -1 means a value is unmapped, and therefore unused in the Huffman
            // image.
            debug_assert!(num_htree_groups_max > 0);
            let Some(mut map) = try_vec_filled(num_htree_groups_max as usize, -1) else {
                // SAFETY: `dec` is valid and non-aliasing per caller contract.
                unsafe { vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory) };
                return goto_error(huffman_image, huffman_tables, htree_groups, ok);
            };
            num_htree_groups = 0;
            for i in 0..huffman_pixs {
                // Get the current mapping for the group and remap the Huffman image.
                // SAFETY: `huffman_image` holds `huffman_pixs` initialized `u32` values.
                let mapped_group = &mut map[unsafe { *huffman_image.add(i as usize) } as usize];
                if *mapped_group == -1 {
                    *mapped_group = num_htree_groups;
                    num_htree_groups += 1;
                }
                // SAFETY: Same valid allocation bounds for `huffman_image`.
                unsafe { *huffman_image.add(i as usize) = *mapped_group as u32 };
            }
            mapping = Some(map);
        } else {
            num_htree_groups = num_htree_groups_max;
        }
        if num_htree_groups == 1 {
            WebPSafeFree(huffman_image as *mut c_void);
            huffman_image = ptr::null_mut();
            // SAFETY: `hdr` points to valid `(*dec).hdr` with no aliasing references.
            unsafe { (*hdr).huffman_subsample_bits = 0 };
        }
    }

    // SAFETY: `br` points to initialized `(*dec).br` with no aliasing references.
    if unsafe { (*br).eos } != 0 {
        return goto_error(huffman_image, huffman_tables, htree_groups, ok);
    }

    // mapping must outlive mapping_ptr; do not move/reassign mapping until the helper returns.
    let mapping_ptr = mapping.as_ref().map_or(ptr::null(), |m| m.as_ptr());
    // SAFETY:
    // - `dec` is valid and non-aliasing per caller contract.
    // - `huffman_tables` is zero-initialized (checked above and re-cleared on recursive
    //   `is_level0 == 0` return) with no aliasing references.
    // - `&mut htree_groups` is a valid exclusive local out-pointer.
    // - `mapping_ptr` is null (`num_htree_groups == num_htree_groups_max`) or points to
    //   `num_htree_groups_max` initialized values in `-1..num_htree_groups` from live `mapping`.
    if unsafe {
        ReadHuffmanCodesHelper(
            color_cache_bits,
            num_htree_groups,
            num_htree_groups_max,
            mapping_ptr,
            dec,
            huffman_tables,
            &mut htree_groups,
        )
    } == 0
    {
        return goto_error(huffman_image, huffman_tables, htree_groups, ok);
    }
    ok = 1;

    // All OK. Finalize pointers.
    // SAFETY: `hdr` points to valid `(*dec).hdr` with no aliasing references.
    unsafe {
        (*hdr).huffman_image = huffman_image;
        (*hdr).num_htree_groups = num_htree_groups;
        (*hdr).htree_groups = htree_groups;
    }

    fn goto_error(
        huffman_image: *mut u32,
        huffman_tables: *mut HuffmanTables,
        htree_groups: *mut HTreeGroup,
        ok: c_int,
    ) -> c_int {
        if ok == 0 {
            // SAFETY: On error, `huffman_image`, `huffman_tables`, and `htree_groups` are owned
            // or exclusively accessed here with no aliasing references.
            unsafe {
                WebPSafeFree(huffman_image as *mut c_void);
                vp8l_huffman_tables_deallocate(huffman_tables);
                vp8l_htree_groups_free(htree_groups);
            }
        }
        ok
    }

    goto_error(huffman_image, huffman_tables, htree_groups, ok)
}

/// Helper function for reading the different Huffman codes and storing them in
/// 'huffman_tables' and 'htree_groups'.
/// If mapping is NULL 'num_htree_groups_max' must equal 'num_htree_groups'.
/// If it is not NULL, it maps 'num_htree_groups_max' indices to the
/// 'num_htree_groups' groups. If 'num_htree_groups_max' > 'num_htree_groups',
/// some of those indices map to -1. This is used for non-balanced codes to
/// limit memory usage.
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a valid initialized `VP8LDecoder`
///   with no active aliasing `&` or `&mut` references to `dec`, `(*dec).br`, or
///   `(*dec).hdr`.
/// - `huffman_tables` must be non-null, aligned, and point to a zero-initialized
///   `HuffmanTables` with no active aliasing `&` or `&mut` references.
/// - `htree_groups` must be non-null, aligned, and writable.
/// - If `mapping` is non-null, it must point to at least `num_htree_groups_max`
///   initialized `c_int` values in `-1..num_htree_groups`.
#[must_use]
#[unsafe(export_name = prefix!(ReadHuffmanCodesHelper))]
pub unsafe extern "C" fn ReadHuffmanCodesHelper(
    color_cache_bits: c_int,
    num_htree_groups: c_int,
    num_htree_groups_max: c_int,
    mapping: *const c_int,
    dec: *mut VP8LDecoder,
    huffman_tables: *mut HuffmanTables,
    htree_groups: *mut *mut HTreeGroup,
) -> c_int {
    unsafe {
        let mut ok = 0;
        let max_alphabet_size = ALPHABET_SIZE[0] as c_int
            + if color_cache_bits > 0 { 1 << color_cache_bits } else { 0 };
        let table_size = TABLE_SIZE[color_cache_bits as usize];

        *htree_groups = ptr::null_mut();
        if (mapping.is_null() && num_htree_groups != num_htree_groups_max)
            || num_htree_groups > num_htree_groups_max
        {
            vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
            return goto_error(ok, huffman_tables, htree_groups);
        }
        // Each Huffman group has 5 trees, each requiring at least 4 bits in the
        // bitstream (20 bits per group).
        if ((*dec).br.len.wrapping_sub((*dec).br.pos) as u64)
            .wrapping_mul(8)
            .wrapping_add(VP8L_LBITS as u64)
            < (num_htree_groups_max as u64).wrapping_mul(20)
        {
            vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
            return goto_error(ok, huffman_tables, htree_groups);
        }

        let Some(mut code_lengths) = try_vec_filled(max_alphabet_size as usize, 0) else {
            vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
            return goto_error(ok, huffman_tables, htree_groups);
        };

        *htree_groups = vp8l_htree_groups_new(num_htree_groups);

        // Cap the segment chunk size to ~320 KB (16 * table_size) for a small number
        // of groups, or ~1 MB (52 * table_size) when there are many groups.
        let total_huffman_table_size = {
            let max_groups_per_chunk = if num_htree_groups > 256 { 52 } else { 16 };
            (if num_htree_groups > max_groups_per_chunk {
                max_groups_per_chunk
            } else {
                num_htree_groups
            }) * table_size as c_int
        };
        if (*htree_groups).is_null()
            || vp8l_huffman_tables_allocate(total_huffman_table_size, huffman_tables) == 0
        {
            vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
            return goto_error(ok, huffman_tables, htree_groups);
        }

        for i in 0..num_htree_groups_max {
            // If the index "i" is unused in the Huffman image, just make sure the
            // coefficients are valid but do not store them.
            if !mapping.is_null() && *mapping.add(i as usize) == -1 {
                for j in 0..HUFFMAN_CODES_PER_META_CODE {
                    let mut alphabet_size = ALPHABET_SIZE[j] as c_int;
                    if j == 0 && color_cache_bits > 0 {
                        alphabet_size += 1 << color_cache_bits;
                    }
                    // Passing in NULL so that nothing gets filled.
                    // SAFETY: `(*dec).br` is an initialized `VP8LBitReader`; `table` is null.
                    if let Err(status) = read_huffman_code(
                        alphabet_size,
                        &mut (*dec).br,
                        &mut code_lengths,
                        ptr::null_mut(),
                    ) {
                        vp8l_set_error(dec, status);
                        return goto_error(ok, huffman_tables, htree_groups);
                    }
                }
            } else {
                let htree_group = &mut *(*htree_groups).add(if mapping.is_null() {
                    i as usize
                } else {
                    *mapping.add(i as usize) as usize
                });
                let htrees = htree_group.htrees.as_mut_ptr();
                let mut total_size: c_int = 0;
                let mut is_trivial_literal: c_int = 1;
                let mut max_bits: c_int = 0;
                for j in 0..HUFFMAN_CODES_PER_META_CODE {
                    let mut alphabet_size = ALPHABET_SIZE[j] as c_int;
                    if j == 0 && color_cache_bits > 0 {
                        alphabet_size += 1 << color_cache_bits;
                    }
                    // SAFETY: `(*dec).br` is initialized and `huffman_tables` was allocated by
                    // `vp8l_huffman_tables_allocate` with no aliasing `&`/`&mut` reference.
                    let size = match read_huffman_code(
                        alphabet_size,
                        &mut (*dec).br,
                        &mut code_lengths,
                        huffman_tables,
                    ) {
                        Ok(s) => s,
                        Err(status) => {
                            *htrees.add(j as usize) = (*(*huffman_tables).curr_segment).curr_table;
                            vp8l_set_error(dec, status);
                            return goto_error(ok, huffman_tables, htree_groups);
                        }
                    };
                    *htrees.add(j as usize) = (*(*huffman_tables).curr_segment).curr_table;
                    if is_trivial_literal != 0 && LITERAL_MAP[j] == 1 {
                        is_trivial_literal = ((**htrees.add(j as usize)).bits == 0) as c_int;
                    }
                    total_size += (**htrees.add(j as usize)).bits as c_int;
                    (*(*huffman_tables).curr_segment).curr_table =
                        (*(*huffman_tables).curr_segment).curr_table.add(size as usize);
                    if j <= HuffIndex::ALPHA as usize {
                        let mut local_max_bits = code_lengths[0];
                        for k in 1..alphabet_size {
                            if code_lengths[k as usize] > local_max_bits {
                                local_max_bits = code_lengths[k as usize];
                            }
                        }
                        max_bits += local_max_bits;
                    }
                }
                htree_group.is_trivial_literal = is_trivial_literal;
                htree_group.is_trivial_code = 0;
                htree_group.is_trivial_alpha =
                    ((**htrees.add(HuffIndex::ALPHA as usize)).bits == 0) as c_int;
                htree_group.literal_arb = 0;
                if is_trivial_literal != 0 {
                    let red = (**htrees.add(HuffIndex::RED as usize)).value;
                    let blue = (**htrees.add(HuffIndex::BLUE as usize)).value;
                    let alpha = (**htrees.add(HuffIndex::ALPHA as usize)).value;
                    htree_group.literal_arb =
                        ((alpha as u32) << 24) | ((red as u32) << 16) | blue as u32;
                    if total_size == 0
                        && (**htrees.add(HuffIndex::GREEN as usize)).value < NUM_LITERAL_CODES
                    {
                        htree_group.is_trivial_code = 1;
                        htree_group.literal_arb |=
                            ((**htrees.add(HuffIndex::GREEN as usize)).value as u32) << 8;
                    }
                } else if htree_group.is_trivial_alpha != 0 {
                    htree_group.literal_arb =
                        (**htrees.add(HuffIndex::ALPHA as usize)).value as u32;
                }
                htree_group.packed_table = ptr::null_mut();
                // SAFETY: `huffman_tables` is allocated with no aliasing reference and `htrees`
                // entries were populated above with disjoint tables of size >= packed table.
                if htree_group.is_trivial_code == 0
                    && max_bits < HUFFMAN_PACKED_BITS as c_int
                    && !build_packed_table(htree_group, huffman_tables)
                {
                    vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
                    return goto_error(ok, huffman_tables, htree_groups);
                }
            }
        }
        ok = 1;

        unsafe fn goto_error(
            ok: c_int,
            huffman_tables: *mut HuffmanTables,
            htree_groups: *mut *mut HTreeGroup,
        ) -> c_int {
            unsafe {
                if ok == 0 {
                    vp8l_huffman_tables_deallocate(huffman_tables);
                    vp8l_htree_groups_free(*htree_groups);
                    *htree_groups = ptr::null_mut();
                }
                ok
            }
        }
        goto_error(ok, huffman_tables, htree_groups)
    }
}

//------------------------------------------------------------------------------
// Scaling.

#[cfg(not(feature = "webp_reduce_size"))]
#[must_use]
fn allocate_and_init_rescaler(dec: &mut VP8LDecoder, io: &mut VP8Io) -> c_int {
    let num_channels = 4;
    let in_width = io.mb_w;
    let out_width = io.scaled_width;
    let in_height = io.mb_h;
    let out_height = io.scaled_height;
    let work_size_bytes =
        WebPRescalerWorkSize(in_width, in_height, out_width, out_height, num_channels);
    let scaled_data_size = out_width as u64;
    // Temporary storage for scaled BGRA data.
    let scaled_data = WebPSafeMalloc(scaled_data_size, size_of::<u32>() as size_t) as *mut u32;
    let memory = WebPSafeMalloc(
        work_size_bytes.wrapping_add(WEBP_ALIGN_CST as u64),
        size_of::<u8>() as size_t,
    ) as *mut u8;
    let rescaler = WebPSafeMalloc(1, size_of::<WebPRescaler>() as size_t) as *mut WebPRescaler;
    if rescaler.is_null() || memory.is_null() || scaled_data.is_null() {
        WebPSafeFree(rescaler as *mut c_void);
        WebPSafeFree(memory as *mut c_void);
        WebPSafeFree(scaled_data as *mut c_void);
        return unsafe { vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory) };
    }
    debug_assert!(dec.rescaler.is_null());
    debug_assert!(dec.rescaler_memory.is_null());

    let work = webp_align(memory) as *mut RescalerT;
    if unsafe {
        webp_rescaler_init(
            rescaler,
            in_width,
            in_height,
            scaled_data as *mut u8,
            out_width,
            out_height,
            0,
            num_channels,
            work,
        )
    } == 0
    {
        WebPSafeFree(rescaler as *mut c_void);
        WebPSafeFree(memory as *mut c_void);
        WebPSafeFree(scaled_data as *mut c_void);
        return unsafe { vp8l_set_error(dec, VP8StatusCode::Vp8StatusInvalidParam) };
    }
    dec.rescaler = rescaler;
    dec.rescaler_memory = memory;
    1
}

//------------------------------------------------------------------------------
// Export to ARGB

/// We have special "export" function since we need to convert from BGRA
#[cfg(not(feature = "webp_reduce_size"))]
fn export(
    rescaler: &mut WebPRescaler,
    colorspace: WebpCspMode,
    rgba_stride: c_int,
    rgba: *mut u8,
) -> c_int {
    let src = rescaler.dst as *mut u32;
    let mut dst = rgba;
    let dst_width = rescaler.dst_width;
    let mut num_lines_out = 0;
    debug_assert!(webp_is_aligned::<u32>(src));
    while (webp_rescaler_has_pending_output(rescaler)) {
        unsafe {
            WebPRescalerExportRow(rescaler);
            WebPMultARGBRow.expect("WebPMultARGBRow must not be set")(src, dst_width, 1);
            VP8LConvertFromBGRA(src, dst_width, colorspace, dst);
            dst = dst.offset(rgba_stride as isize);
        }
        num_lines_out += 1;
    }
    num_lines_out
}

/// Emit scaled rows.
#[cfg(not(feature = "webp_reduce_size"))]
fn emit_rescaled_rows_rgba(
    dec: &VP8LDecoder,
    in_: *mut u8,
    in_stride: c_int,
    mb_h: c_int,
    out: *mut u8,
    out_stride: c_int,
) -> c_int {
    let colorspace = unsafe { (*dec.output).colorspace };
    let mut num_lines_in = 0;
    let mut num_lines_out = 0;
    while (num_lines_in < mb_h) {
        unsafe {
            let row_in = in_.offset((num_lines_in * in_stride) as isize);
            let row_out = out.offset((num_lines_out * out_stride) as isize);
            let lines_left = mb_h - num_lines_in;
            let needed_lines = webp_rescale_needed_lines((*dec).rescaler, lines_left);
            debug_assert!(needed_lines > 0 && needed_lines <= lines_left);
            WebPMultARGBRows(row_in, in_stride, (*dec.rescaler).src_width, needed_lines, 0);
            let lines_imported = WebPRescalerImport(dec.rescaler, lines_left, row_in, in_stride);
            debug_assert!(lines_imported == needed_lines);
            num_lines_in += lines_imported;
            num_lines_out += export(&mut *dec.rescaler, colorspace, out_stride, row_out);
        }
    }
    num_lines_out
}

/// Emit rows without any scaling.
fn emit_rows(
    colorspace: WebpCspMode,
    mut row_in: *const u8,
    in_stride: c_int,
    mb_w: c_int,
    mb_h: c_int,
    out: *mut u8,
    out_stride: c_int,
) -> c_int {
    let out_bpp = match colorspace {
        WebpCspMode::MODE_RGBA
        | WebpCspMode::MODE_BGRA
        | WebpCspMode::MODE_ARGB
        | WebpCspMode::MODE_rgbA
        | WebpCspMode::MODE_bgrA
        | WebpCspMode::MODE_Argb => 4,
        WebpCspMode::MODE_RGB | WebpCspMode::MODE_BGR => 3,
        WebpCspMode::MODE_RGBA_4444 | WebpCspMode::MODE_RGB_565 | WebpCspMode::MODE_rgbA_4444 => 2,
        _ => 0,
    };
    unsafe {
        if mb_h > 0
            && out_bpp != 0
            && in_stride == mb_w * size_of::<u32>() as c_int
            && out_stride == mb_w * out_bpp
        {
            if let Some(total_pixels) = mb_w.checked_mul(mb_h) {
                debug_assert!(webp_is_aligned::<u32>(row_in));
                VP8LConvertFromBGRA(row_in as *const u32, total_pixels, colorspace, out);
                return mb_h;
            }
        }
        let mut lines = mb_h;
        let mut row_out = out;
        while lines > 0 {
            lines -= 1;
            debug_assert!(webp_is_aligned::<u32>(row_in));
            VP8LConvertFromBGRA(row_in as *const u32, mb_w, colorspace, row_out);
            row_in = row_in.offset(in_stride as isize);
            row_out = row_out.offset(out_stride as isize);
        }
    }
    mb_h // Num rows out == num rows in.
}

//------------------------------------------------------------------------------
// Export to YUVA

fn convert_to_yuva(src: *const u32, width: c_int, y_pos: c_int, output: &WebPDecBuffer) {
    unsafe {
        let buf = &output.u.yuva;

        // first, the luma plane
        WebPConvertARGBToY.expect("WebPConvertARGBToY must be set")(
            src,
            buf.y.offset(y_pos as isize * buf.y_stride as isize),
            width,
        );

        // then U/V planes
        {
            let u = buf.u.offset((y_pos >> 1) as isize * buf.u_stride as isize);
            let v = buf.v.offset((y_pos >> 1) as isize * buf.v_stride as isize);
            // even lines: store values
            // odd lines: average with previous values
            WebPConvertARGBToUV.expect("WebPConvertARGBToUV must be set")(
                src,
                u,
                v,
                width,
                if (y_pos & 1) == 0 { 1 } else { 0 },
            );
        }
        // Lastly, store alpha if needed.
        if webp_is_alpha_mode(output.colorspace) && !buf.a.is_null() {
            let a = buf.a.offset(y_pos as isize * buf.a_stride as isize);
            if cfg!(target_endian = "big") {
                WebPExtractAlpha.expect("WebPExtractAlpha must be set")(
                    src as *const u8,
                    0,
                    width,
                    1,
                    a,
                    0,
                );
            } else {
                WebPExtractAlpha.expect("WebPExtractAlpha must be set")(
                    (src as *const u8).add(3),
                    0,
                    width,
                    1,
                    a,
                    0,
                );
            }
        }
    }
}

fn export_yuva(dec: &VP8LDecoder, mut y_pos: c_int) -> c_int {
    unsafe {
        let rescaler = &mut *dec.rescaler;
        let src = rescaler.dst as *mut u32;
        let dst_width = rescaler.dst_width;
        let mut num_lines_out = 0;
        debug_assert!(webp_is_aligned::<u32>(src));
        while webp_rescaler_has_pending_output(rescaler) {
            WebPRescalerExportRow(rescaler);
            WebPMultARGBRow.expect("WebPMultARGBRow must be set")(src, dst_width, 1);
            convert_to_yuva(src, dst_width, y_pos, &*dec.output);
            y_pos += 1;
            num_lines_out += 1;
        }
        num_lines_out
    }
}

fn emit_rescaled_rows_yuva(
    dec: &VP8LDecoder,
    mut in_: *mut u8,
    in_stride: c_int,
    mb_h: c_int,
) -> c_int {
    let mut num_lines_in = 0;
    let mut y_pos = dec.last_out_row;
    while num_lines_in < mb_h {
        unsafe {
            let lines_left = mb_h - num_lines_in;
            let needed_lines = webp_rescale_needed_lines(dec.rescaler, lines_left);
            WebPMultARGBRows(in_, in_stride, (*dec.rescaler).src_width, needed_lines, 0);
            let lines_imported = WebPRescalerImport(dec.rescaler, lines_left, in_, in_stride);
            debug_assert!(lines_imported == needed_lines);
            num_lines_in += lines_imported;
            in_ = in_.add(needed_lines as usize * in_stride as usize);
            y_pos += export_yuva(dec, y_pos);
        }
    }
    y_pos
}

fn channel_offset(c: usize) -> isize {
    if cfg!(target_endian = "big") {
        c as isize
    } else {
        (3 - c) as isize
    }
}

/// Returns true if alpha[] has non-0xff values.
/// alpha is assumed to be stored as 32-bit RGBA.
///
/// # Safety
///
/// `alpha` must point to at least `height * y_step` bytes of accessible memory,
/// with each row having at least `4 * width` bytes.
unsafe fn check_non_opaque(alpha: *const u8, width: c_int, height: c_int, y_step: c_int) -> c_int {
    unsafe {
        WebPInitAlphaProcessing();
        let mut a = alpha;
        for _ in 0..height {
            if WebPHasAlpha32b.expect("WebPHasAlpha32b must be set")(a, width) {
                return 1;
            }
            a = a.offset(y_step as isize);
        }
        0
    }
}

/// # Safety
///
/// `in_` and `tmp_rgb` must point to valid buffers of sufficient size for `io.mb_w`
/// and `io.mb_h`, and `dec.output` must be a valid YUVA output buffer.
unsafe fn emit_rows_yuva(
    in_: *const u8,
    io: &VP8Io,
    in_stride: c_int,
    tmp_rgb: *mut u16,
    dec: &mut VP8LDecoder,
) -> c_int {
    unsafe {
        let mut y_pos = dec.last_out_row;
        let width = io.mb_w;
        let mut num_rows = io.mb_h;
        let y_pos_final = y_pos + num_rows;
        let yuva = &(*dec.output).u.yuva;
        let y_stride = yuva.y_stride;
        let u_stride = yuva.u_stride;
        let v_stride = yuva.v_stride;
        let a_stride = yuva.a_stride;
        let mut dst_a =
            if webp_is_alpha_mode((*dec.output).colorspace) { yuva.a } else { ptr::null_mut() };
        let mut dst_y = yuva.y.offset(y_pos as isize * y_stride as isize);
        let mut dst_u = yuva.u.offset((y_pos >> 1) as isize * u_stride as isize);
        let mut dst_v = yuva.v.offset((y_pos >> 1) as isize * v_stride as isize);
        let mut r_ptr = in_.offset(channel_offset(1));
        let mut g_ptr = in_.offset(channel_offset(2));
        let mut b_ptr = in_.offset(channel_offset(3));
        let mut a_ptr: *const u8 = ptr::null();
        let mut has_alpha = 0;

        // Make sure the lines are processed two by two from the start.
        debug_assert!(y_pos % 2 == 0);
        // Make sure num_rows is even. y_pos_final will check if it not.
        num_rows &= !1;

        if !dst_a.is_null() {
            dst_a = dst_a.offset(y_pos as isize * a_stride as isize);
            a_ptr = in_.offset(channel_offset(0));
            has_alpha = check_non_opaque(a_ptr, width, num_rows, in_stride);
        }

        // Process pairs of lines.
        WebPImportYUVAFromRGBA.expect("WebPImportYUVAFromRGBA must be set")(
            r_ptr, g_ptr, b_ptr, a_ptr, /* step= */ 4, in_stride, has_alpha, width, num_rows,
            tmp_rgb, y_stride, u_stride, v_stride, a_stride, dst_y, dst_u, dst_v, dst_a,
        );

        y_pos += num_rows;
        if y_pos_final == io.crop_bottom - io.crop_top && y_pos < y_pos_final {
            debug_assert!(y_pos + 1 == y_pos_final);
            // If we output the last line of an image with odd height.
            dst_y = dst_y.offset(num_rows as isize * y_stride as isize);
            dst_u = dst_u.offset((num_rows >> 1) as isize * u_stride as isize);
            dst_v = dst_v.offset((num_rows >> 1) as isize * v_stride as isize);
            r_ptr = r_ptr.offset(num_rows as isize * in_stride as isize);
            g_ptr = g_ptr.offset(num_rows as isize * in_stride as isize);
            b_ptr = b_ptr.offset(num_rows as isize * in_stride as isize);
            if !dst_a.is_null() {
                dst_a = dst_a.offset(num_rows as isize * a_stride as isize);
                a_ptr = a_ptr.offset(num_rows as isize * in_stride as isize);
                has_alpha = check_non_opaque(a_ptr, width, /* height= */ 1, in_stride);
            }
            WebPImportYUVAFromRGBALastLine.expect("WebPImportYUVAFromRGBALastLine must be set")(
                r_ptr, g_ptr, b_ptr, a_ptr, /* step= */ 4, has_alpha, width, tmp_rgb, dst_y,
                dst_u, dst_v, dst_a,
            );
            y_pos = y_pos_final;
        }
        y_pos
    }
}

//------------------------------------------------------------------------------
// Cropping.

/// Sets (*io).mb_y, (*io).mb_h & (*io).mb_w according to start row, end row and
/// crop options. Also updates the input data pointer, so that it points to the
/// start of the cropped window. Note that pixels are in ARGB format even if
/// 'in_data' is u8*.
/// Returns true if the crop window is not empty.
#[must_use]
unsafe fn set_crop_window(
    io: &mut VP8Io,
    mut y_start: c_int,
    mut y_end: c_int,
    in_data: *mut *mut u8,
    pixel_stride: c_int,
) -> bool {
    unsafe {
        debug_assert!(y_start < y_end);
        debug_assert!(io.crop_left < io.crop_right);
        if y_end > io.crop_bottom {
            y_end = io.crop_bottom; // make sure we don't overflow on last row.
        }
        if y_start < io.crop_top {
            let delta = io.crop_top - y_start;
            y_start = io.crop_top;
            *in_data = (*in_data).add(delta as usize * pixel_stride as usize);
        }
        if y_start >= y_end {
            // Crop window is empty.
            return false;
        }

        *in_data = (*in_data).offset(io.crop_left as isize * size_of::<u32>() as isize);

        io.mb_y = y_start - io.crop_top;
        io.mb_w = io.crop_right - io.crop_left;
        io.mb_h = y_end - y_start;
        true // Non-empty crop window.
    }
}

//------------------------------------------------------------------------------

#[inline(always)]
fn get_meta_index(image: *const u32, xsize: c_int, bits: c_int, x: c_int, y: c_int) -> c_int {
    if bits == 0 {
        0
    } else {
        unsafe { *image.add((xsize * (y >> bits) + (x >> bits)) as usize) as c_int }
    }
}

#[inline(always)]
fn get_htree_group_for_pos(hdr: &VP8LMetadata, x: c_int, y: c_int) -> *mut HTreeGroup {
    let meta_index =
        get_meta_index(hdr.huffman_image, hdr.huffman_xsize, hdr.huffman_subsample_bits, x, y);
    debug_assert!(meta_index < hdr.num_htree_groups);
    unsafe { hdr.htree_groups.add(meta_index as usize) }
}

//------------------------------------------------------------------------------
// Main loop, with custom row-processing function

/// Callback for processing decoded ARGB rows.
///
/// If `wait_for_biggest_batch` is true, wait for enough data to fill the
/// `argb_cache` as much as possible (usually `NUM_ARGB_CACHE_ROWS`).
type ProcessRowsFunc = Option<fn(dec: &mut VP8LDecoder, row: c_int, wait_for_biggest_batch: c_int)>;

fn apply_inverse_transforms(
    dec: &mut VP8LDecoder,
    start_row: c_int,
    num_rows: c_int,
    rows: *const u32,
) {
    let cache_pixs = dec.width * num_rows;
    let end_row = start_row + num_rows;
    let mut rows_in = rows;
    let rows_out = dec.argb_cache;

    // Inverse transforms.
    for n in (0..dec.next_transform).rev() {
        let transform = &dec.transforms[n as usize];
        unsafe { VP8LInverseTransform(transform, start_row, end_row, rows_in, rows_out) };
        rows_in = rows_out;
    }
    if rows_in != rows_out {
        // No transform called, hence just copy.
        unsafe {
            memcpy(
                rows_out as *mut c_void,
                rows_in as *const c_void,
                cache_pixs as usize * size_of::<u32>(),
            );
        }
    }
}

/// Returns the full-image pixel offset corresponding to the start of the
/// current sliding window buffer ('dec->window_start_row').
#[inline(always)]
unsafe fn get_window_offset(dec: *const VP8LDecoder) -> ptrdiff_t {
    unsafe { (*dec).window_start_row as ptrdiff_t * (*dec).width as ptrdiff_t }
}

/// Converts a pixel offset within the sliding window buffer back to a full-image
/// pixel offset.
#[inline(always)]
unsafe fn get_absolute_offset(dec: *const VP8LDecoder, window_offset: ptrdiff_t) -> c_int {
    unsafe { (window_offset + get_window_offset(dec)) as c_int }
}

/// Returns the pixel offset of image row 'row' relative to the start of the
/// sliding window buffer.
#[inline(always)]
unsafe fn get_window_row_offset(dec: *const VP8LDecoder, row: c_int) -> ptrdiff_t {
    unsafe { (row - (*dec).window_start_row) as ptrdiff_t * (*dec).width as ptrdiff_t }
}

/// Processes (transforms, scales & color-converts) the rows decoded after the
/// last call.
fn process_rows(dec: &mut VP8LDecoder, row: c_int, wait_for_biggest_batch: c_int) {
    unsafe {
        // In case of YUV conversion and if we do not need to get to the last row.
        if wait_for_biggest_batch != 0 {
            // In case of YUV conversion, and if we do not use the whole cropping
            // region.
            if !webp_is_rgb_mode((*dec.output).colorspace)
                && row >= (*dec.io).crop_top
                && row < (*dec.io).crop_bottom
            {
                // Make sure the number of rows to process is even.
                if (row - (*dec.io).crop_top) % 2 != 0 {
                    return;
                }
                // Make sure the cache is as full as possible.
                if row % NUM_ARGB_CACHE_ROWS != 0 && (row + 1) % NUM_ARGB_CACHE_ROWS != 0 {
                    return;
                }
            } else {
                if row % NUM_ARGB_CACHE_ROWS != 0 {
                    return;
                }
            }
        }
        let last_row = dec.last_row;
        let rows = dec.pixels.offset(get_window_row_offset(dec, last_row));
        let num_rows = row - last_row;

        debug_assert!(row <= (*dec.io).crop_bottom);
        // We can't process more than NUM_ARGB_CACHE_ROWS at a time (that's the size
        // of argb_cache), but we currently don't need more than that.
        debug_assert!(num_rows <= NUM_ARGB_CACHE_ROWS);
        if num_rows > 0 {
            // Emit output.
            let io = dec.io;
            let in_stride = (*io).width * size_of::<u32>() as c_int; // in unit of RGBA
            let mut rows_data = if dec.next_transform == 0 && (*io).use_scaling == 0 {
                rows as *mut u8
            } else {
                apply_inverse_transforms(dec, dec.last_row, num_rows, rows);
                dec.argb_cache as *mut u8
            };
            if !set_crop_window(&mut *io, dec.last_row, row, &mut rows_data, in_stride) {
                // Nothing to output (this time).
            } else {
                let output = dec.output;
                if webp_is_rgb_mode((*output).colorspace) {
                    // convert to RGBA
                    let buf = &(*output).u.rgba;
                    let rgba: *mut u8 = buf.rgba.offset((dec.last_out_row * buf.stride) as isize);
                    let num_rows_out =
                        if cfg!(not(feature = "webp_reduce_size")) && (*io).use_scaling != 0 {
                            emit_rescaled_rows_rgba(
                                dec,
                                rows_data,
                                in_stride,
                                (*io).mb_h,
                                rgba,
                                buf.stride,
                            )
                        } else {
                            emit_rows(
                                (*output).colorspace,
                                rows_data,
                                in_stride,
                                (*io).mb_w,
                                (*io).mb_h,
                                rgba,
                                buf.stride,
                            )
                        };
                    // Update 'last_out_row'.
                    dec.last_out_row += num_rows_out;
                } else {
                    // convert to YUVA
                    dec.last_out_row = if (*io).use_scaling != 0 {
                        emit_rescaled_rows_yuva(dec, rows_data, in_stride, (*io).mb_h)
                    } else {
                        emit_rows_yuva(rows_data, &*io, in_stride, dec.accumulated_rgb_pixels, dec)
                    };
                }
                debug_assert!(dec.last_out_row <= (*output).height);
            }
        }

        // Update 'last_row'.
        dec.last_row = row;
        debug_assert!(dec.last_row <= dec.height);
    }
}

/// Row-processing for the special case when alpha data contains only one
/// transform (color indexing), and trivial non-green literals.
fn is_8b_optimizable(hdr: &VP8LMetadata) -> bool {
    if hdr.color_cache_size > 0 {
        return false;
    }
    // When the Huffman tree contains only one symbol, we can skip the
    // call to ReadSymbol() for red/blue/alpha channels.
    for i in 0..hdr.num_htree_groups {
        unsafe {
            let htrees = (*hdr.htree_groups.add(i as usize)).htrees;
            if (*htrees[HuffIndex::RED as usize]).bits > 0 {
                return false;
            }
            if (*htrees[HuffIndex::BLUE as usize]).bits > 0 {
                return false;
            }
            if (*htrees[HuffIndex::ALPHA as usize]).bits > 0 {
                return false;
            }
        }
    }
    return true;
}

fn alpha_apply_filter(
    alph_dec: &mut ALPHDecoder,
    first_row: c_int,
    last_row: c_int,
    mut out: *mut u8,
    stride: c_int,
) {
    if alph_dec.filter != WebPFilterType::None {
        let mut prev_line = alph_dec.prev_line;
        unsafe {
            debug_assert!(WebPUnfilters[alph_dec.filter as usize].is_some());
            for y in first_row..last_row {
                WebPUnfilters[alph_dec.filter as usize]
                    .expect("WebPUnfilters[alph_dec.filter] must be set")(
                    prev_line, out, out, stride,
                );
                prev_line = out;
                out = out.add(stride as usize);
            }
        }
        alph_dec.prev_line = prev_line;
    }
}

fn extract_paletted_alpha_rows(dec: &mut VP8LDecoder, last_row: c_int) {
    // For horizontal, vertical and gradient filtering, we need to decode the part
    // above the crop_top row, in order to have the correct spatial predictors.
    let alph_dec = unsafe { &mut *((*dec.io).opaque as *mut ALPHDecoder) };
    let top_row = if alph_dec.filter == WebPFilterType::None {
        unsafe { (*dec.io).crop_top }
    } else {
        dec.last_row
    };
    let first_row = if dec.last_row < top_row { top_row } else { dec.last_row };
    debug_assert!(last_row <= unsafe { (*dec.io).crop_bottom });
    unsafe {
        webp_shift_alpha_window(alph_dec, dec.last_out_row, last_row);
    }
    if last_row > first_row {
        // Special method for paletted alpha data. We only process the cropped area.
        let width = unsafe { (*dec.io).width };
        let out =
            unsafe { alph_dec.output.offset(get_alpha_window_row_offset(alph_dec, first_row)) };
        let in_ =
            unsafe { (dec.pixels as *const u8).offset(get_window_row_offset(dec, first_row)) };
        let transform = &dec.transforms[0];
        debug_assert!(dec.next_transform == 1);
        debug_assert!(transform.type_ == VP8LImageTransformType::ColorIndexingTransform);
        unsafe {
            vp8l_color_index_inverse_transform_alpha(transform, first_row, last_row, in_, out);
        }
        alpha_apply_filter(alph_dec, first_row, last_row, out, width);
        dec.last_out_row = last_row;
    }
    dec.last_row = last_row;
}

//------------------------------------------------------------------------------
// Helper functions for fast pattern copy (8b and 32b)

/// cyclic rotation of pattern word
#[inline(always)]
fn rotate_8b(v: u32) -> u32 {
    if cfg!(target_endian = "big") {
        (v & 0xff000000u32) >> 24 | v << 8
    } else {
        (v & 0xffu32) << 24 | v >> 8
    }
}

/// copy 1, 2 or 4-bytes pattern
#[inline(always)]
unsafe fn copy_small_pattern_8b(
    mut src: *const u8,
    mut dst: *mut u8,
    mut length: c_int,
    mut pattern: u32,
) {
    unsafe {
        // align 'dst' to 4-bytes boundary. Adjust the pattern along the way.
        while !webp_is_aligned::<u32>(dst) {
            *dst = *src;
            dst = dst.add(1);
            src = src.add(1);
            pattern = rotate_8b(pattern);
            length -= 1;
        }
        // Copy the pattern 4 bytes at a time.
        for i in 0..(length >> 2) {
            *(dst as *mut u32).add(i as usize) = pattern;
        }
        // Finish with left-overs. 'pattern' is still correctly positioned,
        // so no rotate_8b() call is needed.
        for i in ((length >> 2) << 2)..length {
            *dst.add(i as usize) = *src.add(i as usize);
        }
    }
}

#[inline(always)]
unsafe fn copy_block_8b(dst: *mut u8, dist: c_int, length: c_int) {
    unsafe {
        let src = dst.offset(-dist as isize) as *const u8;
        if length >= 8 {
            let mut pattern = 0u32;
            match dist {
                1 => {
                    pattern = *src as u32;
                    // arm doesn't like multiply that much
                    if cfg!(target_arch = "arm") {
                        pattern |= pattern << 8;
                        pattern |= pattern << 16;
                    } else {
                        pattern = 0x01010101u32.wrapping_mul(pattern);
                    }
                }
                2 => {
                    if cfg!(not(target_endian = "big")) {
                        memcpy(
                            &mut pattern as *mut _ as *mut c_void,
                            src as *const c_void,
                            size_of::<u16>(),
                        );
                    } else {
                        pattern = ((*src as u32) << 8) | *src.add(1) as u32;
                    }
                    if cfg!(target_arch = "arm") {
                        pattern |= pattern << 16;
                    } else {
                        pattern = 0x00010001u32.wrapping_mul(pattern);
                    }
                }
                4 => {
                    memcpy(
                        &mut pattern as *mut _ as *mut c_void,
                        src as *const c_void,
                        size_of::<u32>(),
                    );
                }
                _ => {
                    goto_copy(dist, length, dst, src);
                    return;
                }
            }
            copy_small_pattern_8b(src, dst, length, pattern);
            return;
        }
        unsafe fn goto_copy(dist: c_int, length: c_int, dst: *mut u8, src: *const u8) {
            unsafe {
                if dist >= length {
                    // no overlap -> use memcpy()
                    memcpy(
                        dst as *mut c_void,
                        src as *const c_void,
                        length as usize * size_of::<u8>(),
                    );
                } else {
                    for i in 0..length {
                        *dst.add(i as usize) = *src.add(i as usize);
                    }
                }
            }
        }

        goto_copy(dist, length, dst, src);
    }
}

#[inline(always)]
unsafe fn copy_block_32b(dst: *mut u32, dist: c_int, length: c_int) {
    unsafe {
        let src = dst.offset(-dist as isize) as *const u32;
        let len = length as usize;
        if dist >= length {
            // Non-overlapping copy: handle short copies inline to avoid libc::memcpy call
            // overhead and caller-saved register spills in decode_image_data.
            if len <= 16 {
                let mut i = 0usize;
                while i + 2 <= len {
                    let v = ptr::read_unaligned(src.add(i) as *const u64);
                    ptr::write_unaligned(dst.add(i) as *mut u64, v);
                    i += 2;
                }
                if i < len {
                    *dst.add(i) = *src.add(i);
                }
            } else {
                ptr::copy_nonoverlapping(src, dst, len);
            }
        } else if dist == 1 {
            let pix = *src;
            if len == 1 {
                *dst = pix;
            } else {
                let pattern = (pix as u64) | ((pix as u64) << 32);
                let mut i = 0usize;
                while i + 2 <= len {
                    ptr::write_unaligned(dst.add(i) as *mut u64, pattern);
                    i += 2;
                }
                if i < len {
                    *dst.add(i) = pix;
                }
            }
        } else if dist == 2 {
            let pattern = ptr::read_unaligned(src as *const u64);
            let mut i = 0usize;
            while i + 2 <= len {
                ptr::write_unaligned(dst.add(i) as *mut u64, pattern);
                i += 2;
            }
            if i < len {
                *dst.add(i) = *src.add(i);
            }
        } else {
            // Overlapping copy with dist >= 3 (>= 12 bytes apart), so 8-byte (2-pixel)
            // chunks never self-overlap.
            let mut i = 0usize;
            while i + 2 <= len {
                let v = ptr::read_unaligned(src.add(i) as *const u64);
                ptr::write_unaligned(dst.add(i) as *mut u64, v);
                i += 2;
            }
            if i < len {
                *dst.add(i) = *src.add(i);
            }
        }
    }
}

//------------------------------------------------------------------------------

/// Returns the maximum number of previous rows that a backward reference can
/// reach. Linear distance codes span up to LZ77_WINDOW_SIZE pixels, while the 2D
/// neighborhood distance codes in kCodeToPlane (see PlaneCodeToDistance) have
/// yoffset <= 7 and xoffset <= 8, reaching up to 7 * width + 8 pixels.
fn get_max_distance_rows(width: c_int) -> c_int {
    let max_plane_dist = 7 * width + 8;
    let max_dist =
        if LZ77_WINDOW_SIZE > max_plane_dist { LZ77_WINDOW_SIZE } else { max_plane_dist };
    (max_dist + width - 1) / width
}

/// Returns the number of rows to allocate in a sliding window buffer of width
/// 'width' and image height 'height' that needs to retain at least
/// 'max_history_rows' previous rows.
pub fn vp8l_get_window_rows(width: c_int, height: c_int, max_history_rows: c_int) -> c_int {
    // A backward reference of MAX_LENGTH pixels starting mid-row can span 1 extra
    // row beyond ceil(MAX_LENGTH / width).
    let max_length_rows = (MAX_LENGTH as c_int + width - 1) / width + 1;
    // Minimum rows required in the window at any shift point:
    // - max_history_rows: backward-reference history prior to last_row/saved_row.
    // - NUM_ARGB_CACHE_ROWS: decoded rows queued before ProcessRows/SaveState.
    // - max_length_rows: headroom for a MAX_LENGTH copy before the next shift.
    // - 2: 1 for the current partially-decoded row + 1 for the (num_window_rows -
    //   1) margin in GetWindowLimit().
    let min_rows = max_history_rows + NUM_ARGB_CACHE_ROWS + max_length_rows + 2;
    // Allocate 2x min_rows so that ShiftWindow() shifts ~min_rows at a time
    // rather than on every batch, amortizing the memmove() cost.
    let num_window_rows = 2 * min_rows;
    if num_window_rows < height {
        num_window_rows
    } else {
        height
    }
}

/// Returns the number of rows to allocate in the internal sliding window buffer
/// (capped to 'height' if the entire image fits within the window).
fn get_window_rows(width: c_int, height: c_int) -> c_int {
    vp8l_get_window_rows(width, height, get_max_distance_rows(width))
}

/// Returns the pixel offset threshold within the window buffer at which the
/// window must be shifted forward to make room for further decoding, or 0 if
/// sliding window mode is disabled (e.g., when the full image fits in memory or
/// no row processing callback is active).
unsafe fn get_window_limit(
    dec: *const VP8LDecoder,
    height: c_int,
    has_process_func: c_int,
) -> ptrdiff_t {
    unsafe {
        if has_process_func == 0 || (*dec).num_window_rows >= height {
            return 0;
        }
        ((*dec).num_window_rows - 1) as ptrdiff_t * (*dec).width as ptrdiff_t
            - MAX_LENGTH as ptrdiff_t
    }
}

/// Shifts rows prior to 'min_keep_row' out of 'data' (which holds pixels of
/// size 'elem_size' starting at row '*window_start_row' up to window pixel
/// offset 'src_offset'), updates '*window_start_row', and returns the number of
/// shifted pixels (or 0 if no shift occurred).
pub unsafe fn vp8l_shift_window_buffer(
    data: *mut c_void,
    width: c_int,
    elem_size: size_t,
    min_keep_row: c_int,
    src_offset: ptrdiff_t,
    window_start_row: &mut c_int,
) -> ptrdiff_t {
    let shift_rows = min_keep_row - *window_start_row;
    if shift_rows <= 0 {
        return 0;
    }
    let shift_pixels = shift_rows as ptrdiff_t * width as ptrdiff_t;
    let copy_pixels = src_offset - shift_pixels;
    if copy_pixels > 0 {
        unsafe {
            memmove(
                data,
                (data as *const u8).add(shift_pixels as usize * elem_size) as *const c_void,
                copy_pixels as size_t * elem_size,
            );
        }
    }
    *window_start_row += shift_rows;
    shift_pixels
}

/// Shifts already-processed rows out of the sliding window buffer if
/// 'src_offset' has reached 'window_limit', retaining enough history rows for
/// maximum backward-reference distance and incremental checkpoints.
/// Returns the number of pixels shifted, or 0 if no shift occurred.
unsafe fn shift_window(
    dec: *mut VP8LDecoder,
    data: *mut c_void,
    src_offset: ptrdiff_t,
    window_limit: ptrdiff_t,
    elem_size: size_t,
) -> ptrdiff_t {
    unsafe {
        if window_limit == 0 || src_offset < window_limit {
            return 0;
        }
        let width = (*dec).width;
        let mut min_row = (*dec).last_row;
        if (*dec).incremental != 0 {
            let saved_row = (*dec).saved_last_pixel / width;
            if saved_row < min_row {
                min_row = saved_row;
            }
        }
        let min_window_start_row = min_row - get_max_distance_rows(width);
        vp8l_shift_window_buffer(
            data,
            width,
            elem_size,
            min_window_start_row,
            src_offset,
            &mut (*dec).window_start_row,
        )
    }
}

/// Shifts the 8-bit paletted alpha sliding window buffer and updates active
/// decode pointers if 'src' has reached 'window_limit'.
unsafe fn shift_window_8b(
    dec: *mut VP8LDecoder,
    data: *mut u8,
    window_limit: ptrdiff_t,
    src: &mut *mut u8,
    src_end_offset: &mut ptrdiff_t,
    src_last_offset: &mut ptrdiff_t,
) {
    let shift_pixels = unsafe {
        shift_window(
            dec,
            data as *mut c_void,
            (*src).offset_from(data),
            window_limit,
            size_of::<u8>(),
        )
    };
    if shift_pixels > 0 {
        unsafe {
            *src = (*src).offset(-shift_pixels);
        }
        *src_end_offset -= shift_pixels;
        *src_last_offset -= shift_pixels;
    }
}

/// Shifts the 32-bit ARGB sliding window buffer and updates active decode
/// pointers if 'src' has reached 'window_limit'.
unsafe fn shift_window_32b(
    dec: *mut VP8LDecoder,
    data: *mut u32,
    window_limit: ptrdiff_t,
    has_color_cache: bool,
    src: &mut *mut u32,
    last_cached: &mut *mut u32,
    src_end_offset: &mut ptrdiff_t,
    src_last_offset: &mut ptrdiff_t,
) {
    let shift_pixels = unsafe {
        shift_window(
            dec,
            data as *mut c_void,
            (*src).offset_from(data),
            window_limit,
            size_of::<u32>(),
        )
    };
    if shift_pixels > 0 {
        unsafe {
            *src = (*src).offset(-shift_pixels);
            if has_color_cache {
                *last_cached = (*last_cached).offset(-shift_pixels);
            } else {
                // Without a color cache, last_cached stays at data and would underflow.
                *last_cached = *src;
            }
        }
        *src_end_offset -= shift_pixels;
        *src_last_offset -= shift_pixels;
    }
}

#[must_use]
unsafe fn decode_alpha_data(
    dec: *mut VP8LDecoder,
    data: *mut u8,
    width: c_int,
    height: c_int,
    last_row: c_int,
) -> c_int {
    unsafe {
        let mut ok = 1;
        let mut row = (*dec).last_pixel / width;
        let mut col = (*dec).last_pixel % width;
        let br = &mut (*dec).br;
        let hdr = &(*dec).hdr;
        let window_limit = get_window_limit(dec, height, /* has_process_func= */ 1);
        let mut src = data.offset((*dec).last_pixel as isize - get_window_offset(dec));
        // End of data.
        let mut src_end_offset: ptrdiff_t = get_window_row_offset(dec, height);
        // Last pixel to decode.
        let mut src_last_offset: ptrdiff_t = get_window_row_offset(dec, last_row);
        let data_limit_offset: ptrdiff_t = if window_limit > 0 {
            (*dec).num_window_rows as ptrdiff_t * width as ptrdiff_t
        } else {
            src_end_offset
        };
        let len_code_limit = NUM_LITERAL_CODES as c_int + NUM_LENGTH_CODES as c_int;
        let mask = hdr.huffman_mask;
        debug_assert!(src.offset_from(data) <= src_end_offset);
        debug_assert!(last_row <= height);
        debug_assert!(is_8b_optimizable(hdr));

        while br.eos == 0 && src.offset_from(data) < src_last_offset {
            let htree_group = get_htree_group_for_pos(hdr, col, row);
            // Beginning of a block or inside a block if we reached it through a
            // backward reference.
            let block_start = src;
            let block_end: *const u8 = if mask == !0 && window_limit == 0 {
                // No block, we decode until src_last.
                debug_assert!(src_last_offset <= data_limit_offset);
                data.offset(src_last_offset)
            } else {
                let line_size_left = (width - col) as u32;
                let block_size_left =
                    if mask == !0 { line_size_left } else { (mask + 1 - (col & mask)) as u32 };
                // End of the block if it is full, or end of the line.
                let step =
                    if block_size_left < line_size_left { block_size_left } else { line_size_left };
                src.add(step as usize)
            };
            while br.eos == 0 && (src as *const u8) < block_end {
                vp8l_fill_bit_window(br);
                let code = read_symbol((*htree_group).htrees[HuffIndex::GREEN as usize], br);
                if code < NUM_LITERAL_CODES as c_int {
                    // Literal
                    *src = code as u8;
                    src = src.add(1);
                } else if code < len_code_limit {
                    // Backward reference
                    let length_sym = code - NUM_LITERAL_CODES as c_int;
                    let length = get_copy_length(length_sym, br);
                    let dist_symbol =
                        read_symbol((*htree_group).htrees[HuffIndex::DIST as usize], br);
                    vp8l_fill_bit_window(br);
                    let dist_code = get_copy_distance(dist_symbol, br);
                    let dist = plane_code_to_distance(width, dist_code);
                    let src_offset = src.offset_from(data);
                    if src_offset >= dist as isize && src_end_offset - src_offset >= length as isize
                    {
                        // GetWindowLimit() reserves MAX_LENGTH headroom past the current row.
                        debug_assert!(src_offset + length as isize <= data_limit_offset);
                        copy_block_8b(src, dist, length);
                    } else {
                        ok = 0;
                        return goto_end(ok, br, dec, src, data, src_end_offset);
                    }
                    src = src.add(length as usize);
                } else {
                    // Not reached
                    ok = 0;
                    return goto_end(ok, br, dec, src, data, src_end_offset);
                }
                br.eos = c_int::from(vp8l_is_end_of_stream(br));
            }
            col += src.offset_from(block_start) as c_int;
            while col >= width {
                col -= width;
                row += 1;
                if row <= last_row
                    && (row % NUM_ARGB_CACHE_ROWS == 0
                        || (window_limit > 0 && src.offset_from(data) >= window_limit))
                {
                    extract_paletted_alpha_rows(&mut *dec, row);
                    shift_window_8b(
                        dec,
                        data,
                        window_limit,
                        &mut src,
                        &mut src_end_offset,
                        &mut src_last_offset,
                    );
                }
            }
        }
        // Process the remaining rows corresponding to last row-block.
        extract_paletted_alpha_rows(&mut *dec, if row > last_row { last_row } else { row });

        unsafe fn goto_end(
            ok: c_int,
            br: &mut VP8LBitReader,
            dec: *mut VP8LDecoder,
            src: *const u8,
            data: *const u8,
            src_end_offset: ptrdiff_t,
        ) -> c_int {
            unsafe {
                br.eos = c_int::from(vp8l_is_end_of_stream(br));
                if ok == 0 || (br.eos != 0 && src.offset_from(data) < src_end_offset) {
                    return vp8l_set_error(
                        dec,
                        if br.eos != 0 {
                            VP8StatusCode::Vp8StatusSuspended
                        } else {
                            VP8StatusCode::Vp8StatusBitstreamError
                        },
                    );
                }
                (*dec).last_pixel = get_absolute_offset(dec, src.offset_from(data));
                ok
            }
        }

        goto_end(ok, br, dec, src, data, src_end_offset)
    }
}

fn save_state(dec: &mut VP8LDecoder, last_pixel: c_int) {
    debug_assert!(dec.incremental != 0);
    dec.saved_br = dec.br.clone();
    dec.saved_last_pixel = last_pixel;
    if dec.hdr.color_cache_size > 0 {
        unsafe {
            vp8l_color_cache_copy(&dec.hdr.color_cache, &mut dec.hdr.saved_color_cache);
        }
    }
}

fn restore_state(dec: &mut VP8LDecoder) {
    debug_assert!(dec.br.eos != 0);
    dec.status = VP8StatusCode::Vp8StatusSuspended;
    dec.br = dec.saved_br.clone();
    dec.last_pixel = dec.saved_last_pixel;
    if dec.hdr.color_cache_size > 0 {
        unsafe {
            vp8l_color_cache_copy(&dec.hdr.saved_color_cache, &mut dec.hdr.color_cache);
        }
    }
}

const SYNC_EVERY_N_ROWS: c_int = 8; // minimum number of rows between check-points

/// Decodes the current literal pixel (whose GREEN symbol 'code' <
/// NUM_LITERAL_CODES has already been read) and any subsequent literal pixels in
/// the current tile and row, leaving *src_ptr and *col_ptr at the last decoded
/// literal pixel for AdvanceByOne.
#[inline(always)]
unsafe fn decode_literals(
    htree_group: &HTreeGroup,
    mut code: c_int,
    width: c_int,
    mask: c_int,
    data: *const u32,
    src_last_offset: ptrdiff_t,
    is_trivial_alpha: c_int,
    /* WEBP_RESTRICT */ br: &mut VP8LBitReader,
    src_ptr: &mut *mut u32,
    col_ptr: &mut c_int,
) {
    unsafe {
        let mut src = *src_ptr;
        let col = *col_ptr;
        // Bound the run to the end of the current Huffman tile or image row so we
        // don't cross a tile boundary (where htree_group changes) or row boundary.
        let tile_end_col = (col | mask) as u32;
        let max_col =
            if tile_end_col < (width - 1) as u32 { tile_end_col as c_int } else { width - 1 };
        let mut fast_end_offset = src.offset_from(data) + (max_col - col) as ptrdiff_t;
        let mut lbr = br.clone(); // Local copy keeps bit-reader state in registers.
        if fast_end_offset >= src_last_offset {
            fast_end_offset = src_last_offset - 1;
        }
        loop {
            // 'code' holds the literal's GREEN channel (0..255); read RED, BLUE, ALPHA.
            let red = read_symbol(htree_group.htrees[HuffIndex::RED as usize], &mut lbr);
            vp8l_fill_bit_window(&mut lbr);
            let blue = read_symbol(htree_group.htrees[HuffIndex::BLUE as usize], &mut lbr);
            let alpha = if is_trivial_alpha != 0 {
                htree_group.literal_arb as c_int
            } else {
                read_symbol(htree_group.htrees[HuffIndex::ALPHA as usize], &mut lbr)
            };
            if vp8l_is_end_of_stream(&lbr) {
                break;
            }
            *src =
                ((alpha as u32) << 24) | ((red as u32) << 16) | ((code as u32) << 8) | blue as u32;
            if src.offset_from(data) >= fast_end_offset {
                break;
            }
            // Peek at the next symbol: if it's another literal (code < 256), stay in
            // this tight loop; otherwise rewind bit_pos so the outer loop handles it.
            vp8l_fill_bit_window(&mut lbr);
            let bit_pos = lbr.bit_pos;
            code = read_symbol(htree_group.htrees[HuffIndex::GREEN as usize], &mut lbr);
            if code >= NUM_LITERAL_CODES as c_int {
                lbr.bit_pos = bit_pos;
                break;
            }
            src = src.add(1);
        }
        *br = lbr;
        *col_ptr = col + src.offset_from(*src_ptr) as c_int;
        *src_ptr = src;
    }
}

#[must_use]
unsafe fn decode_image_data(
    dec: *mut VP8LDecoder,
    data: *mut u32,
    width: c_int,
    height: c_int,
    last_row: c_int,
    process_func: ProcessRowsFunc,
) -> c_int {
    unsafe {
        let mut row = (*dec).last_pixel / width;
        let mut col = (*dec).last_pixel % width;
        let /* WEBP_RESTRICT */ br = &mut (*dec).br;
        let hdr = &mut (*dec).hdr;
        let window_limit =
            get_window_limit(dec, height, if process_func.is_some() { 1 } else { 0 });
        let mut src = data.offset((*dec).last_pixel as isize - get_window_offset(dec));
        let mut last_cached = src;
        let mut src_end_offset = get_window_row_offset(dec, height);
        let mut src_last_offset = get_window_row_offset(dec, last_row);
        let data_limit_offset = if window_limit > 0 {
            (*dec).num_window_rows as ptrdiff_t * width as ptrdiff_t
        } else {
            src_end_offset
        };
        let len_code_limit = NUM_LITERAL_CODES as c_int + NUM_LENGTH_CODES as c_int;
        let color_cache_limit = len_code_limit + hdr.color_cache_size;
        let mut next_sync_row = if (*dec).incremental != 0 { row } else { 1 << 24 };
        let color_cache =
            if hdr.color_cache_size > 0 { &mut hdr.color_cache } else { ptr::null_mut() };
        let mask = hdr.huffman_mask;
        let mut htree_group = if src.offset_from(data) < src_last_offset {
            get_htree_group_for_pos(hdr, col, row)
        } else {
            ptr::null_mut()
        };
        debug_assert!((*dec).last_row < last_row);
        debug_assert!(src_last_offset <= src_end_offset);

        #[inline(always)]
        unsafe fn advance_by_one(
            src: &mut *mut u32,
            col: &mut c_int,
            row: &mut c_int,
            width: c_int,
            last_row: c_int,
            process_func: &ProcessRowsFunc,
            color_cache: *mut VP8LColorCache,
            dec: *mut VP8LDecoder,
            last_cached: &mut *mut u32,
            data: *mut u32,
            window_limit: ptrdiff_t,
            src_end_offset: &mut ptrdiff_t,
            src_last_offset: &mut ptrdiff_t,
            src_stop: &mut *mut u32,
            data_limit_offset: ptrdiff_t,
        ) {
            unsafe {
                *src = (*src).add(1);
                *col = *col + 1;
                if *col >= width {
                    *col = 0;
                    *row += 1;
                    if process_func.is_some() {
                        if *row <= last_row {
                            process_func.expect("process_func is not set")(
                                &mut *dec, *row, /* wait_for_biggest_batch= */ 1,
                            );
                        }
                    }
                    if !color_cache.is_null() {
                        while *last_cached < *src {
                            vp8l_color_cache_insert(&*color_cache, **last_cached);
                            *last_cached = (*last_cached).add(1);
                        }
                    }
                    shift_window_32b(
                        dec,
                        data,
                        window_limit,
                        !color_cache.is_null(),
                        src,
                        last_cached,
                        src_end_offset,
                        src_last_offset,
                    );
                    *src_stop = data.add((*src_last_offset).clamp(0, data_limit_offset) as usize);
                }
            }
        }

        let mut src_stop = data.add(src_last_offset.clamp(0, data_limit_offset) as usize);

        // Fast path: register-cached LSB-aligned 64-bit bit window with branchless 32-bit
        // refills while at least 20 bytes remain in the input buffer (EOS impossible).
        macro_rules! refill_fast {
            ($bits:expr, $bits_left:expr, $buf_ptr:expr) => {{
                let need = $bits_left <= 32;
                let next32 = u32::from_le(ptr::read_unaligned($buf_ptr as *const u32)) as u64;
                let shifted = next32.wrapping_shl($bits_left);
                if need {
                    $bits |= shifted;
                }
                $buf_ptr = $buf_ptr.add((need as usize) << 2);
                $bits_left += (need as u32) << 5;
            }};
        }
        macro_rules! read_symbol_fast {
            ($table:expr, $bits:expr, $bits_left:expr) => {{
                let mut t = ($table).add(($bits as usize) & HUFFMAN_TABLE_MASK as usize);
                let mut nbits = (*t).bits as u32;
                let mut sym = (*t).value as c_int;
                if nbits > HUFFMAN_TABLE_BITS {
                    $bits >>= HUFFMAN_TABLE_BITS;
                    $bits_left -= HUFFMAN_TABLE_BITS;
                    t = t.add(
                        sym as usize
                            + (($bits as usize)
                                & ((1usize << (nbits - HUFFMAN_TABLE_BITS)) - 1)),
                    );
                    nbits = (*t).bits as u32;
                    sym = (*t).value as c_int;
                }
                $bits >>= nbits;
                $bits_left -= nbits;
                sym
            }};
        }
        macro_rules! read_copy_val_fast {
            ($sym:expr, $bits:expr, $bits_left:expr) => {{
                let s = $sym;
                if s < 4 {
                    s + 1
                } else {
                    let extra_bits = ((s - 2) >> 1) as u32;
                    let offset = (2 + (s & 1)) << extra_bits;
                    let extra = ($bits as u32) & ((1u32 << extra_bits) - 1);
                    $bits >>= extra_bits;
                    $bits_left -= extra_bits;
                    offset + extra as c_int + 1
                }
            }};
        }

        if br.eos == 0 && br.pos >= 8 && br.len >= 20 && br.pos <= br.len - 20 {
            while br.bit_pos >= 32 && br.pos <= br.len - 20 {
                vp8l_fill_bit_window(br);
            }
            if br.eos == 0 && br.bit_pos >= 0 && br.bit_pos < 32 && br.pos <= br.len - 20 {
                let fast_buf_end = br.buf.add(br.len - 20);
                let mut bits: u64 = br.val >> (br.bit_pos as u32);
                let mut bits_left: u32 = (64 - br.bit_pos) as u32;
                let mut buf_ptr: *const u8 = br.buf.add(br.pos);

                while src < src_stop && buf_ptr <= fast_buf_end {
                    if row >= next_sync_row {
                        refill_fast!(bits, bits_left, buf_ptr);
                        let bp = 64 - bits_left;
                        br.val = bits << bp;
                        br.bit_pos = bp as c_int;
                        br.pos = buf_ptr.offset_from(br.buf) as usize;
                        let last_pixel = get_absolute_offset(dec, src.offset_from(data));
                        save_state(&mut *dec, last_pixel);
                        next_sync_row = row + SYNC_EVERY_N_ROWS;
                    }
                    if (col & mask) == 0 {
                        htree_group = get_htree_group_for_pos(hdr, col, row);
                    }
                    debug_assert!(!htree_group.is_null());
                    if (*htree_group).is_trivial_code != 0 {
                        *src = (*htree_group).literal_arb;
                        advance_by_one(
                            &mut src,
                            &mut col,
                            &mut row,
                            width,
                            last_row,
                            &process_func,
                            color_cache,
                            dec,
                            &mut last_cached,
                            data,
                            window_limit,
                            &mut src_end_offset,
                            &mut src_last_offset,
                            &mut src_stop,
                            data_limit_offset,
                        );
                        continue;
                    }
                    refill_fast!(bits, bits_left, buf_ptr);
                    let mut code = if !(*htree_group).packed_table.is_null() {
                        let entry = &*(*htree_group)
                            .packed_table
                            .add((bits as usize) & (HUFFMAN_PACKED_TABLE_SIZE - 1));
                        if entry.bits < BITS_SPECIAL_MARKER {
                            let nb = entry.bits as u32;
                            bits >>= nb;
                            bits_left -= nb;
                            *src = entry.value;
                            advance_by_one(
                                &mut src,
                                &mut col,
                                &mut row,
                                width,
                                last_row,
                                &process_func,
                                color_cache,
                                dec,
                                &mut last_cached,
                                data,
                                window_limit,
                                &mut src_end_offset,
                                &mut src_last_offset,
                                &mut src_stop,
                                data_limit_offset,
                            );
                            continue;
                        } else {
                            let nb = (entry.bits - BITS_SPECIAL_MARKER) as u32;
                            bits >>= nb;
                            bits_left -= nb;
                            entry.value as c_int
                        }
                    } else {
                        read_symbol_fast!(
                            (*htree_group).htrees[HuffIndex::GREEN as usize],
                            bits,
                            bits_left
                        )
                    };

                    // Literal
                    if code < NUM_LITERAL_CODES as c_int {
                        if (*htree_group).is_trivial_literal != 0 {
                            *src = (*htree_group).literal_arb | ((code as u32) << 8);
                            advance_by_one(
                                &mut src,
                                &mut col,
                                &mut row,
                                width,
                                last_row,
                                &process_func,
                                color_cache,
                                dec,
                                &mut last_cached,
                                data,
                                window_limit,
                                &mut src_end_offset,
                                &mut src_last_offset,
                                &mut src_stop,
                                data_limit_offset,
                            );
                            continue;
                        }
                        // Decode a run of literals within the current Huffman tile and row,
                        // handing off any non-literal GREEN symbol directly without rewinding.
                        let tile_end_col = (col | mask) as u32;
                        let max_col = if tile_end_col < (width - 1) as u32 {
                            tile_end_col as c_int
                        } else {
                            width - 1
                        };
                        let max_end = src.add((max_col - col) as usize);
                        let last_valid = src_stop.sub(1);
                        let fast_end = if max_end < last_valid { max_end } else { last_valid };
                        let green_t = (*htree_group).htrees[HuffIndex::GREEN as usize];
                        let red_t = (*htree_group).htrees[HuffIndex::RED as usize];
                        let blue_t = (*htree_group).htrees[HuffIndex::BLUE as usize];
                        let start_src = src;

                        if (*htree_group).is_trivial_alpha != 0 {
                            let alpha_shifted = (*htree_group).literal_arb << 24;
                            loop {
                                let red = read_symbol_fast!(red_t, bits, bits_left);
                                refill_fast!(bits, bits_left, buf_ptr);
                                let blue = read_symbol_fast!(blue_t, bits, bits_left);
                                *src = alpha_shifted
                                    | ((red as u32) << 16)
                                    | ((code as u32) << 8)
                                    | (blue as u32);
                                if src >= fast_end || buf_ptr > fast_buf_end {
                                    code = -1;
                                    break;
                                }
                                refill_fast!(bits, bits_left, buf_ptr);
                                code = read_symbol_fast!(green_t, bits, bits_left);
                                src = src.add(1);
                                if code >= NUM_LITERAL_CODES as c_int {
                                    break;
                                }
                            }
                        } else {
                            let alpha_t = (*htree_group).htrees[HuffIndex::ALPHA as usize];
                            loop {
                                let red = read_symbol_fast!(red_t, bits, bits_left);
                                refill_fast!(bits, bits_left, buf_ptr);
                                let blue = read_symbol_fast!(blue_t, bits, bits_left);
                                let alpha = read_symbol_fast!(alpha_t, bits, bits_left);
                                *src = ((alpha as u32) << 24)
                                    | ((red as u32) << 16)
                                    | ((code as u32) << 8)
                                    | (blue as u32);
                                if src >= fast_end || buf_ptr > fast_buf_end {
                                    code = -1;
                                    break;
                                }
                                refill_fast!(bits, bits_left, buf_ptr);
                                code = read_symbol_fast!(green_t, bits, bits_left);
                                src = src.add(1);
                                if code >= NUM_LITERAL_CODES as c_int {
                                    break;
                                }
                            }
                        }
                        col += src.offset_from(start_src) as c_int;
                        if code < 0 {
                            advance_by_one(
                                &mut src,
                                &mut col,
                                &mut row,
                                width,
                                last_row,
                                &process_func,
                                color_cache,
                                dec,
                                &mut last_cached,
                                data,
                                window_limit,
                                &mut src_end_offset,
                                &mut src_last_offset,
                                &mut src_stop,
                                data_limit_offset,
                            );
                            continue;
                        }
                    }

                    // Backward reference
                    if code < len_code_limit {
                        let length_sym = code - NUM_LITERAL_CODES as c_int;
                        let length = read_copy_val_fast!(length_sym, bits, bits_left);
                        refill_fast!(bits, bits_left, buf_ptr);
                        let dist_symbol = read_symbol_fast!(
                            (*htree_group).htrees[HuffIndex::DIST as usize],
                            bits,
                            bits_left
                        );
                        refill_fast!(bits, bits_left, buf_ptr);
                        let dist_code = read_copy_val_fast!(dist_symbol, bits, bits_left);
                        let dist = plane_code_to_distance(width, dist_code);

                        let src_offset = src.offset_from(data);
                        if src_offset < dist as isize
                            || src_end_offset - src_offset < length as isize
                        {
                            return vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
                        }
                        debug_assert!(src_offset + length as isize <= data_limit_offset);
                        copy_block_32b(src, dist, length);
                        src = src.add(length as usize);
                        col += length;
                        while col >= width {
                            col -= width;
                            row += 1;
                            if process_func.is_some() {
                                if row <= last_row {
                                    process_func.expect("process_func is not set")(
                                        &mut *dec, row, /* wait_for_biggest_batch= */ 1,
                                    );
                                }
                            }
                        }
                        debug_assert!(src.offset_from(data) <= src_end_offset);
                        if (col & mask) != 0 {
                            htree_group = get_htree_group_for_pos(hdr, col, row);
                        }
                        if !color_cache.is_null() {
                            while last_cached < src {
                                vp8l_color_cache_insert(&*color_cache, *last_cached);
                                last_cached = last_cached.add(1);
                            }
                        }
                        shift_window_32b(
                            dec,
                            data,
                            window_limit,
                            !color_cache.is_null(),
                            &mut src,
                            &mut last_cached,
                            &mut src_end_offset,
                            &mut src_last_offset,
                        );
                        src_stop = data.add(src_last_offset.clamp(0, data_limit_offset) as usize);
                    } else if code < color_cache_limit as c_int {
                        // Color cache
                        let key = code - len_code_limit as c_int;
                        debug_assert!(!color_cache.is_null());
                        while last_cached < src {
                            vp8l_color_cache_insert(&*color_cache, *last_cached);
                            last_cached = last_cached.add(1);
                        }
                        *src = vp8l_color_cache_lookup(&*color_cache, key as u32);
                        advance_by_one(
                            &mut src,
                            &mut col,
                            &mut row,
                            width,
                            last_row,
                            &process_func,
                            color_cache,
                            dec,
                            &mut last_cached,
                            data,
                            window_limit,
                            &mut src_end_offset,
                            &mut src_last_offset,
                            &mut src_stop,
                            data_limit_offset,
                        );
                    } else {
                        // Not reached
                        return vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
                    }
                }

                // Sync register-cached bit reader back to `br` before tail loop / exit.
                if buf_ptr <= br.buf.add(br.len - 4) {
                    refill_fast!(bits, bits_left, buf_ptr);
                }
                if bits_left == 0 {
                    br.val = 0;
                    br.bit_pos = 64;
                } else {
                    let bp = 64 - bits_left;
                    br.val = bits << bp;
                    br.bit_pos = bp as c_int;
                }
                br.pos = buf_ptr.offset_from(br.buf) as usize;
            }
        }

        while src.offset_from(data) < src_last_offset {

            if row >= next_sync_row {
                let last_pixel = get_absolute_offset(dec, src.offset_from(data));
                save_state(&mut *dec, last_pixel);
                next_sync_row = row + SYNC_EVERY_N_ROWS;
            }
            // Only update when changing tile. Note we could use this test:
            // if "((((prev_col ^ col) | prev_row ^ row)) > mask)" -> tile changed
            // but that's actually slower and needs storing the previous col/row.
            if (col & mask) == 0 {
                htree_group = get_htree_group_for_pos(hdr, col, row);
            }
            debug_assert!(!htree_group.is_null());
            if (*htree_group).is_trivial_code != 0 {
                *src = (*htree_group).literal_arb;
                advance_by_one(
                    &mut src,
                    &mut col,
                    &mut row,
                    width,
                    last_row,
                    &process_func,
                    color_cache,
                    dec,
                    &mut last_cached,
                    data,
                    window_limit,
                    &mut src_end_offset,
                    &mut src_last_offset,
                    &mut src_stop,
                    data_limit_offset,
                );
                continue;
            }
            vp8l_fill_bit_window(br);
            let code = if !(*htree_group).packed_table.is_null() {
                let c = read_packed_symbols(&*htree_group, br, &mut *src);
                if vp8l_is_end_of_stream(br) {
                    break;
                }
                if c == PACKED_NON_LITERAL_CODE {
                    advance_by_one(
                        &mut src,
                        &mut col,
                        &mut row,
                        width,
                        last_row,
                        &process_func,
                        color_cache,
                        dec,
                        &mut last_cached,
                        data,
                        window_limit,
                        &mut src_end_offset,
                        &mut src_last_offset,
                        &mut src_stop,
                        data_limit_offset,
                    );
                    continue;
                }
                c
            } else {
                read_symbol((*htree_group).htrees[HuffIndex::GREEN as usize], br)
            };
            // Literal
            if code < NUM_LITERAL_CODES as c_int {
                if (*htree_group).is_trivial_literal != 0 {
                    if vp8l_is_end_of_stream(br) {
                        break;
                    }
                    *src = (*htree_group).literal_arb | ((code as u32) << 8);
                } else {
                    // Pass literal 1 or 0 so the compiler constant-folds the in-loop
                    // alpha check and elides read_symbol for trivial alpha.
                    if (*htree_group).is_trivial_alpha != 0 {
                        decode_literals(
                            &*htree_group,
                            code,
                            width,
                            mask,
                            data,
                            src_last_offset,
                            /* is_trivial_alpha= */ 1,
                            br,
                            &mut src,
                            &mut col,
                        );
                    } else {
                        decode_literals(
                            &*htree_group,
                            code,
                            width,
                            mask,
                            data,
                            src_last_offset,
                            /* is_trivial_alpha= */ 0,
                            br,
                            &mut src,
                            &mut col,
                        );
                    }
                    if vp8l_is_end_of_stream(br) {
                        break;
                    }
                }
                advance_by_one(
                    &mut src,
                    &mut col,
                    &mut row,
                    width,
                    last_row,
                    &process_func,
                    color_cache,
                    dec,
                    &mut last_cached,
                    data,
                    window_limit,
                    &mut src_end_offset,
                    &mut src_last_offset,
                    &mut src_stop,
                    data_limit_offset,
                );
                continue;
            // Backward reference
            } else if code < len_code_limit {
                let length_sym = code - NUM_LITERAL_CODES as c_int;
                let length = get_copy_length(length_sym, br);
                let dist_symbol = read_symbol((*htree_group).htrees[HuffIndex::DIST as usize], br);
                vp8l_fill_bit_window(br);
                let dist_code = get_copy_distance(dist_symbol, br);
                let dist = plane_code_to_distance(width, dist_code);

                if vp8l_is_end_of_stream(br) {
                    break;
                }
                let src_offset = src.offset_from(data);
                if src_offset < dist as isize || src_end_offset - src_offset < length as isize {
                    return vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
                } else {
                    // GetWindowLimit() reserves MAX_LENGTH headroom past the current row.
                    debug_assert!(src_offset + length as isize <= data_limit_offset);
                    copy_block_32b(src, dist, length);
                }
                src = src.add(length as usize);
                col += length;
                while col >= width {
                    col -= width;
                    row += 1;
                    if process_func.is_some() {
                        if row <= last_row {
                            process_func.expect("process_func is not set")(
                                &mut *dec, row, /* wait_for_biggest_batch= */ 1,
                            );
                        }
                    }
                }
                // Because of the check done above (before 'src' was incremented by
                // 'length'), the following holds true.
                debug_assert!(src.offset_from(data) <= src_end_offset);
                if (col & mask) != 0 {
                    htree_group = get_htree_group_for_pos(hdr, col, row);
                }
                if !color_cache.is_null() {
                    while last_cached < src {
                        vp8l_color_cache_insert(&*color_cache, *last_cached);
                        last_cached = last_cached.add(1);
                    }
                }
                shift_window_32b(
                    dec,
                    data,
                    window_limit,
                    !color_cache.is_null(),
                    &mut src,
                    &mut last_cached,
                    &mut src_end_offset,
                    &mut src_last_offset,
                );
            } else if code < color_cache_limit as c_int {
                // Color cache
                let key = code - len_code_limit as c_int;
                debug_assert!(!color_cache.is_null());
                if vp8l_is_end_of_stream(br) {
                    break;
                }
                while last_cached < src {
                    vp8l_color_cache_insert(&*color_cache, *last_cached);
                    last_cached = last_cached.add(1);
                }
                *src = vp8l_color_cache_lookup(&*color_cache, key as u32);
                advance_by_one(
                    &mut src,
                    &mut col,
                    &mut row,
                    width,
                    last_row,
                    &process_func,
                    color_cache,
                    dec,
                    &mut last_cached,
                    data,
                    window_limit,
                    &mut src_end_offset,
                    &mut src_last_offset,
                    &mut src_stop,
                    data_limit_offset,
                );
                continue;
            } else {
                // Not reached
                return vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
            }
        }

        br.eos = c_int::from(vp8l_is_end_of_stream(br));
        // In incremental decoding:
        // br->eos && src < src_last: if 'br' reached the end of the buffer and
        // 'src_last' has not been reached yet, there is not enough data. 'dec' has to
        // be reset until there is more data.
        // !br->eos && src < src_last: this cannot happen as either the buffer is
        // fully read, either enough has been read to reach 'src_last'.
        // src >= src_last: 'src_last' is reached, all is fine. 'src' can actually go
        // beyond 'src_last' in case the image is cropped and an LZ77 goes further.
        // The buffer might have been enough or there is some left. 'br->eos' does
        // not matter.
        let src_offset = src.offset_from(data);
        debug_assert!(
            (*dec).incremental == 0
                || (br.eos != 0 && src_offset < src_last_offset)
                || src_offset >= src_last_offset
        );
        if (*dec).incremental != 0 && br.eos != 0 && src_offset < src_last_offset {
            restore_state(&mut *dec);
        } else if ((*dec).incremental != 0 && src_offset >= src_last_offset) || br.eos == 0 {
            // Process the remaining rows corresponding to last row-block.
            if process_func.is_some() {
                process_func.expect("process_func is not set")(
                    &mut *dec,
                    if row > last_row { last_row } else { row },
                    /* wait_for_biggest_batch= */ 0,
                );
            }
            (*dec).status = VP8StatusCode::Vp8StatusOk;
            (*dec).last_pixel = get_absolute_offset(dec, src.offset_from(data));
        } else {
            // if not incremental, and we are past the end of buffer (eos=1), then this
            // is a real bitstream error.
            return vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
        }
        1
    }
}

// -----------------------------------------------------------------------------
// VP8LTransform

fn clear_transform(transform: &mut VP8LTransform) {
    WebPSafeFree(transform.data as *mut c_void);
    transform.data = ptr::null_mut();
}

/// For security reason, we need to remap the color map to span
/// the total possible bundled values, and not just the num_colors.
#[must_use]
unsafe fn expand_color_map(num_colors: c_int, transform: &mut VP8LTransform) -> c_int {
    unsafe {
        let final_num_colors = 1 << (8 >> transform.bits);
        let new_color_map = WebPSafeMalloc(final_num_colors as u64, size_of::<u32>()) as *mut u32;
        if new_color_map.is_null() {
            return 0;
        } else {
            let data = transform.data as *mut u8;
            let new_data = new_color_map as *mut u8;
            *new_color_map.add(0) = *transform.data.add(0);
            for i in 4..(4 * num_colors as usize) {
                // Equivalent to VP8LAddPixels(), on a byte-basis.
                *new_data.add(i) = (*data.add(i)).wrapping_add(*new_data.add(i - 4)) & 0xff;
            }
            for i in (4 * num_colors as usize)..(4 * final_num_colors as usize) {
                *new_data.add(i) = 0; // black tail.
            }
            WebPSafeFree(transform.data as *mut c_void);
            transform.data = new_color_map;
        }
        1
    }
}

/// Only 'xsize' can be modified (by COLOR_INDEXING_TRANSFORM).
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a valid initialized `VP8LDecoder`
///   with no active aliasing `&` or `&mut` references to `dec` or its fields.
#[must_use]
unsafe fn read_transform(xsize: &mut c_int, ysize: c_int, dec: *mut VP8LDecoder) -> c_int {
    unsafe {
        let mut ok = 1;
        let br: *mut VP8LBitReader = &raw mut (*dec).br;
        let transform_idx = (*dec).next_transform as usize;
        let type_: VP8LImageTransformType = std::mem::transmute(vp8l_read_bits(br, 2));

        // Each transform type can only be present once in the stream.
        if ((*dec).transforms_seen & (1 << type_ as u32)) != 0 {
            return 0; // Already there, let's not accept the second same transform.
        }
        (*dec).transforms_seen |= 1 << type_ as u32;

        (*dec).transforms[transform_idx].type_ = type_;
        (*dec).transforms[transform_idx].xsize = *xsize;
        (*dec).transforms[transform_idx].ysize = ysize;
        (*dec).transforms[transform_idx].data = ptr::null_mut();
        (*dec).next_transform += 1;
        debug_assert!((*dec).next_transform <= NUM_TRANSFORMS);

        match type_ {
            VP8LImageTransformType::PredictorTransform
            | VP8LImageTransformType::CrossColorTransform => {
                (*dec).transforms[transform_idx].bits = (MIN_TRANSFORM_BITS as c_int
                    + vp8l_read_bits(br, NUM_TRANSFORM_BITS as c_int) as c_int);
                ok = decode_image_stream(
                    vp8l_sub_sample_size(
                        (*dec).transforms[transform_idx].xsize as u32,
                        (*dec).transforms[transform_idx].bits as u32,
                    ) as c_int,
                    vp8l_sub_sample_size(
                        (*dec).transforms[transform_idx].ysize as u32,
                        (*dec).transforms[transform_idx].bits as u32,
                    ) as c_int,
                    /* is_level0= */ 0,
                    dec,
                    &raw mut (*dec).transforms[transform_idx].data,
                );
            }
            VP8LImageTransformType::ColorIndexingTransform => {
                let num_colors = vp8l_read_bits(br, 8) + 1;
                let bits = if num_colors > 16 {
                    0
                } else if num_colors > 4 {
                    1
                } else if num_colors > 2 {
                    2
                } else {
                    3
                };
                *xsize = vp8l_sub_sample_size((*dec).transforms[transform_idx].xsize as u32, bits)
                    as c_int;
                (*dec).transforms[transform_idx].bits = bits as c_int;
                ok = decode_image_stream(
                    num_colors as c_int,
                    /* ysize= */ 1,
                    /* is_level0= */ 0,
                    dec,
                    &raw mut (*dec).transforms[transform_idx].data,
                );
                if ok != 0
                    && expand_color_map(num_colors as c_int, &mut (*dec).transforms[transform_idx])
                        == 0
                {
                    return vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
                }
            }
            VP8LImageTransformType::SubtractGreenTransform => {}
            _ => {
                debug_assert!(false); // can't happen
            }
        }

        ok
    }
}

// -----------------------------------------------------------------------------
// VP8LMetadata

fn init_metadata(hdr: &mut VP8LMetadata) {
    // Assertion is redundant since vp8l_clear has done that before.
    // debug_assert!(!hdr.is_null());
    *hdr = VP8LMetadata::default();
}

fn clear_metadata(hdr: &mut VP8LMetadata) {
    // Assertion is redundant since vp8l_clear has done that before.
    // debug_assert!(!hdr.is_null());

    WebPSafeFree(hdr.huffman_image as *mut c_void);
    unsafe {
        vp8l_huffman_tables_deallocate(&mut hdr.huffman_tables);
        vp8l_htree_groups_free(hdr.htree_groups);
        vp8l_color_cache_clear(&mut hdr.color_cache);
        vp8l_color_cache_clear(&mut hdr.saved_color_cache);
    }
    init_metadata(hdr);
}

// -----------------------------------------------------------------------------
// VP8LDecoder

/// Allocates and initializes a new lossless decoder instance, or returns null
/// on allocation failure. Callers should release any non-null return value via
/// `VP8LDelete` when finished to avoid leaking memory.
///
/// # Safety
///
/// The caller must ensure all of the following during this call (while
/// `VP8LDspInit` runs):
/// - No other thread concurrently writes to `static mut VP8GetCPUInfo`
///   (`VP8LDspInit` reads it non-atomically).
/// - Whenever `VP8LDspInit` has not yet completed for the current
///   `VP8GetCPUInfo`, no other thread concurrently reads or writes the lossless
///   DSP `static mut` function-pointer tables initialized by `VP8LDspInit`
///   (such as `VP8LPredictors`, `VP8LPredictorsAdd`,
///   `VP8LTransformColorInverse`, and related lossless DSP tables) unless
///   synchronized with `VP8LDspInit`'s internal mutex; that mutex serializes
///   `VP8LDspInit` calls against one another, not against unsynchronized table
///   reads or writes.
///
/// If the returned pointer is non-null, it is exclusively owned, properly
/// aligned, and points to an initialized `VP8LDecoder` valid for reads and
/// writes.
// SAFETY: `prefix!(VP8LNew)` yields the unique C-ABI symbol `VP8LNew` (or
// `R_VP8LNew` under `capi_prefix`) matching `src/dec/vp8li_dec.h`.
#[unsafe(export_name = prefix!(VP8LNew))]
pub unsafe extern "C" fn VP8LNew() -> *mut VP8LDecoder {
    const {
        assert!(size_of::<VP8LDecoder>() > 0);
        assert!(align_of::<VP8LDecoder>() <= align_of::<u64>());
    }
    let dec = WebPSafeMalloc(1, size_of::<VP8LDecoder>()) as *mut VP8LDecoder;
    if dec.is_null() {
        return ptr::null_mut();
    }
    // SAFETY:
    // - `dec` was checked non-null above.
    // - By `WebPSafeMalloc`'s `# Safety-usable invariant`, `dec` points to an
    //   exclusively owned, live, writable allocation of
    //   `1 * size_of::<VP8LDecoder>()` bytes (confirmed non-zero by the `const`
    //   assertion above) aligned to at least `align_of::<u64>()`, which
    //   satisfies `align_of::<VP8LDecoder>()` per the `const` assertion above.
    // - Postcondition: `*dec` is initialized to a valid `VP8LDecoder`.
    unsafe {
        ptr::write(dec, VP8LDecoder { state: VP8LDecodeState::ReadDim, ..VP8LDecoder::default() });
    }

    // SAFETY:
    // - `VP8LDspInit` reads `static mut VP8GetCPUInfo` and writes the lossless
    //   DSP `static mut` function-pointer tables under `LAST_CPU_INFO_USED`'s
    //   mutex only when `VP8GetCPUInfo` differs from the last completed init.
    // - The caller's `# Safety` contract guarantees no concurrent writes to
    //   `VP8GetCPUInfo` and no concurrent unsynchronized reads or writes of the
    //   lossless DSP function-pointer tables when `VP8LDspInit` has not yet
    //   completed for the current `VP8GetCPUInfo`.
    // - Postcondition: The lossless DSP function-pointer tables are initialized
    //   for the current `VP8GetCPUInfo`.
    unsafe {
        VP8LDspInit(); // Init critical function pointers.
    }

    dec
}

/// Frees dec.pixels along with the sub-slice pointers derived from it, to
/// prevent dangling references.
fn clear_internal_buffers(dec: &mut VP8LDecoder) {
    WebPSafeFree(dec.pixels as *mut c_void);
    dec.pixels = ptr::null_mut();
    dec.argb_cache = ptr::null_mut();
    dec.accumulated_rgb_pixels = ptr::null_mut();
    dec.num_window_rows = 0;
    dec.window_start_row = 0;
}

/// Resets the decoder in its initial state, reclaiming memory.
/// Preserves the (*dec).status value.
fn vp8l_clear(dec: *mut VP8LDecoder) {
    if dec.is_null() {
        return;
    }
    let dec = unsafe { &mut *dec };
    clear_metadata(&mut dec.hdr);

    clear_internal_buffers(dec);
    for i in 0..dec.next_transform {
        clear_transform(&mut dec.transforms[i as usize]);
    }
    dec.next_transform = 0;
    dec.transforms_seen = 0;

    if !dec.rescaler.is_null() {
        unsafe {
            WebPSafeFree((*dec.rescaler).dst as *mut c_void);
        }
        WebPSafeFree(dec.rescaler as *mut c_void);
        dec.rescaler = ptr::null_mut();
    }
    WebPSafeFree(dec.rescaler_memory as *mut c_void);
    dec.rescaler_memory = ptr::null_mut();

    dec.output = ptr::null_mut(); // leave no trace behind
}

/// Clears and deallocate a lossless decoder instance.
#[unsafe(export_name = prefix!(VP8LDelete))]
pub unsafe extern "C" fn VP8LDelete(dec: *mut VP8LDecoder) {
    if !dec.is_null() {
        vp8l_clear(dec);
        WebPSafeFree(dec as *mut c_void);
    }
}

fn update_decoder(dec: &mut VP8LDecoder, width: c_int, height: c_int) {
    let hdr = &mut dec.hdr;
    let num_bits = hdr.huffman_subsample_bits;
    dec.width = width;
    dec.height = height;

    hdr.huffman_xsize = vp8l_sub_sample_size(width as u32, num_bits as u32) as c_int;
    hdr.huffman_mask = if num_bits == 0 { !0 } else { (1 << num_bits) - 1 };
}

/// Decodes a transform or level-0 (`is_level0 != 0`) VP8L image stream from `(*dec).br`.
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a valid initialized `VP8LDecoder` with valid
///   `(*dec).br` and `(*dec).hdr` (with `(*dec).hdr.huffman_tables` zero-initialized), and no
///   active `&` or `&mut` references aliasing `dec`, `(*dec).br`, `(*dec).hdr`, or
///   `(*dec).hdr.huffman_tables` across recursive calls.
/// - `decoded_data` must either be null (only when `is_level0 != 0`) or be non-null, properly
///   aligned, valid for writes of `*mut u32`, disjoint from the fields of `*dec` accessed by
///   `decode_image_stream` (`br`, `hdr`, `width`, `height`, `status`, `state`, `last_pixel`,
///   `saved_*`), and if pointing into `(*dec).transforms[..].data`, derived from `dec`'s raw
///   provenance via `&raw mut` so temporary `&mut *dec` calls (`update_decoder`) do not
///   invalidate it.
#[must_use]
unsafe fn decode_image_stream(
    xsize: c_int,
    ysize: c_int,
    is_level0: c_int,
    dec: *mut VP8LDecoder,
    decoded_data: *mut *mut u32,
) -> c_int {
    unsafe {
        let mut ok = 1;
        let mut transform_xsize = xsize;
        let mut transform_ysize = ysize;
        let br: *mut VP8LBitReader = &raw mut (*dec).br;
        let hdr: *mut VP8LMetadata = &raw mut (*dec).hdr;
        let mut data: *mut u32 = ptr::null_mut();
        let mut color_cache_bits = 0;

        // Read the transforms (may recurse).
        if is_level0 != 0 {
            while ok != 0 && vp8l_read_bits(br, 1) != 0 {
                ok = read_transform(&mut transform_xsize, transform_ysize, dec);
            }
        }

        // Color cache
        if ok != 0 && vp8l_read_bits(br, 1) != 0 {
            color_cache_bits = vp8l_read_bits(br, 4);
            ok = (color_cache_bits >= 1 && color_cache_bits <= MAX_CACHE_BITS as u32) as c_int;
            if ok == 0 {
                vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
                return goto_end(ok, data, hdr, decoded_data, is_level0, dec);
            }
        }

        // Read the Huffman codes (may recurse).
        ok = (ok != 0
            && read_huffman_codes(
                dec,
                transform_xsize,
                transform_ysize,
                color_cache_bits as c_int,
                is_level0,
            ) != 0) as c_int;
        if ok == 0 {
            vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
            return goto_end(ok, data, hdr, decoded_data, is_level0, dec);
        }

        // Finish setting up the color-cache
        if color_cache_bits > 0 {
            (*hdr).color_cache_size = 1 << color_cache_bits;
            if vp8l_color_cache_init(&raw mut (*hdr).color_cache, color_cache_bits as c_int) == 0 {
                ok = vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
                return goto_end(ok, data, hdr, decoded_data, is_level0, dec);
            }
        } else {
            (*hdr).color_cache_size = 0;
        }
        update_decoder(&mut *dec, transform_xsize, transform_ysize);

        // level 0 complete
        if is_level0 != 0 {
            (*dec).state = VP8LDecodeState::ReadHdr;
            return goto_end(ok, data, hdr, decoded_data, is_level0, dec);
        }

        {
            let total_size = transform_xsize as u64 * transform_ysize as u64;
            data = WebPSafeMalloc(total_size, size_of::<u32>()) as *mut u32;
            if data.is_null() {
                ok = vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
                return goto_end(ok, data, hdr, decoded_data, is_level0, dec);
            }
        }

        // Use the Huffman trees to decode the LZ77 encoded data.
        ok = decode_image_data(dec, data, transform_xsize, transform_ysize, transform_ysize, None);
        ok = c_int::from(ok != 0 && (*br).eos == 0);

        unsafe fn goto_end(
            ok: c_int,
            data: *mut u32,
            hdr: *mut VP8LMetadata,
            decoded_data: *mut *mut u32,
            is_level0: c_int,
            dec: *mut VP8LDecoder,
        ) -> c_int {
            unsafe {
                if ok == 0 {
                    WebPSafeFree(data as *mut c_void);
                    clear_metadata(&mut *hdr);
                } else {
                    if !decoded_data.is_null() {
                        *decoded_data = data;
                    } else {
                        // We allocate image data in this function only for transforms. At level 0
                        // (that is: not the transforms), we shouldn't have allocated anything.
                        debug_assert!(data.is_null());
                        debug_assert!(is_level0 != 0);
                    }
                    (*dec).last_pixel = 0; // Reset for future DECODE_DATA_FUNC() calls.
                    if is_level0 == 0 {
                        clear_metadata(&mut *hdr);
                    } // Clean up temporary data behind.
                }
                ok
            }
        }
        goto_end(ok, data, hdr, decoded_data, is_level0, dec)
    }
}

//------------------------------------------------------------------------------
/// Allocate internal buffers (*dec).pixels and (*dec).argb_cache.
#[must_use]
fn allocate_internal_buffers_32b(dec: &mut VP8LDecoder, final_width: c_int) -> c_int {
    let num_window_rows = get_window_rows(dec.width, dec.height);
    let num_pixels = dec.width as u64 * num_window_rows as u64;
    // Scratch buffer corresponding to top-prediction row for transforming the
    // first row in the row-blocks. Not needed for paletted alpha.
    let cache_top_pixels = final_width as u64;
    // Scratch buffer for temporary BGRA storage. Not needed for paletted alpha.
    let cache_pixels = final_width as u64 * NUM_ARGB_CACHE_ROWS as u64;
    // Scratch buffer to accumulate RGBA values (hence 4*)for YUV conversion.
    let mut accumulated_rgb_pixels: u64 = 0;

    unsafe {
        if !dec.output.is_null() && !webp_is_rgb_mode((*dec.output).colorspace) {
            let io = &*dec.io;
            let uv_width = (io.crop_right - io.crop_left + 1) >> 1;
            accumulated_rgb_pixels =
                4 * uv_width as u64 * size_of::<u16>() as u64 / size_of::<u32>() as u64;
        }
    }

    let total_num_pixels = num_pixels + cache_top_pixels + cache_pixels + accumulated_rgb_pixels;

    debug_assert!(dec.width <= final_width);
    dec.pixels = WebPSafeMalloc(total_num_pixels, size_of::<u32>()) as *mut u32;
    if dec.pixels.is_null() {
        clear_internal_buffers(dec);
        return unsafe { vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory) };
    }
    dec.num_window_rows = num_window_rows;
    dec.window_start_row = 0;
    dec.argb_cache = unsafe { dec.pixels.add(num_pixels as usize + cache_top_pixels as usize) };
    dec.accumulated_rgb_pixels = if accumulated_rgb_pixels == 0 {
        ptr::null_mut()
    } else {
        unsafe {
            dec.pixels.add(num_pixels as usize + cache_top_pixels as usize + cache_pixels as usize)
                as *mut u16
        }
    };
    1
}

#[must_use]
fn allocate_internal_buffers_8b(dec: &mut VP8LDecoder) -> c_int {
    let num_window_rows = get_window_rows(dec.width, dec.height);
    let total_num_pixels = dec.width as u64 * num_window_rows as u64;
    clear_internal_buffers(dec);
    dec.pixels = WebPSafeMalloc(total_num_pixels, size_of::<u8>()) as *mut u32;
    if dec.pixels.is_null() {
        return unsafe { vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory) };
    }
    dec.num_window_rows = num_window_rows;
    dec.window_start_row = 0;
    1
}

//------------------------------------------------------------------------------

/// Special row-processing that only stores the alpha data.
fn extract_alpha_rows(dec: &mut VP8LDecoder, last_row: c_int, wait_for_biggest_batch: c_int) {
    let mut cur_row = dec.last_row;
    let mut num_rows = last_row - cur_row;
    let mut in_ = unsafe { dec.pixels.offset(get_window_row_offset(dec, cur_row)) };

    if wait_for_biggest_batch != 0 && last_row % NUM_ARGB_CACHE_ROWS != 0 {
        return;
    }
    debug_assert!(last_row <= unsafe { (*dec.io).crop_bottom });
    while num_rows > 0 {
        unsafe {
            let num_rows_to_process =
                if (num_rows > NUM_ARGB_CACHE_ROWS) { NUM_ARGB_CACHE_ROWS } else { num_rows };
            // Extract alpha (which is stored in the green plane).
            let alph_dec = (*dec.io).opaque as *mut ALPHDecoder;
            let output = (*alph_dec).output;
            let width = (*dec.io).width; // the final width (!= (*dec).width)
            let cache_pixs = width * num_rows_to_process;
            let dst;
            let src = (*dec).argb_cache;
            webp_shift_alpha_window(alph_dec, cur_row, cur_row + num_rows_to_process);
            dst = output.offset(get_alpha_window_row_offset(&*alph_dec, cur_row));
            apply_inverse_transforms(dec, cur_row, num_rows_to_process, in_);
            WebPExtractGreen.expect("WebPExtractGreen must be available")(src, dst, cache_pixs);
            alpha_apply_filter(&mut *alph_dec, cur_row, cur_row + num_rows_to_process, dst, width);
            num_rows -= num_rows_to_process;
            in_ = in_.add(num_rows_to_process as usize * dec.width as usize);
            cur_row += num_rows_to_process;
        }
    }
    debug_assert!(cur_row == last_row);
    dec.last_row = last_row;
    dec.last_out_row = last_row;
}

/// Decodes image header for alpha data stored using lossless compression.
/// Returns VP8_STATUS_OK on success, the reason for the failure otherwise.
#[must_use]
pub unsafe fn vp8l_decode_alpha_header(
    alph_dec: *mut ALPHDecoder,
    data: *const u8,
    data_size: size_t,
) -> VP8StatusCode {
    unsafe {
        let mut ok = 0;
        let dec = VP8LNew();

        if dec.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }

        debug_assert!(!alph_dec.is_null());

        (*dec).width = (*alph_dec).width;
        (*dec).height = (*alph_dec).height;
        (*dec).io = &mut (*alph_dec).io;
        (*(*dec).io).opaque = alph_dec as *mut c_void;
        (*(*dec).io).width = (*alph_dec).width;
        (*(*dec).io).height = (*alph_dec).height;

        (*dec).status = VP8StatusCode::Vp8StatusOk;
        vp8l_init_bit_reader(&mut (*dec).br, data, data_size);

        if decode_image_stream(
            (*alph_dec).width,
            (*alph_dec).height,
            /* is_level0= */ 1,
            dec,
            /* decoded_data= */ ptr::null_mut(),
        ) == 0
        {
            return goto_err(dec);
        }

        // Special case: if alpha data uses only the color indexing transform and
        // doesn't use color cache (a frequent case), we will use DecodeAlphaData()
        // method that only needs allocation of 1 byte per pixel (alpha channel).
        if ((*dec).next_transform == 1
            && (*dec).transforms[0].type_ == VP8LImageTransformType::ColorIndexingTransform
            && is_8b_optimizable(&(*dec).hdr))
        {
            (*alph_dec).use_8b_decode = true;
            ok = allocate_internal_buffers_8b(&mut *dec);
        } else {
            // Allocate internal buffers (note that (*dec).width may have changed here).
            (*alph_dec).use_8b_decode = false;
            ok = allocate_internal_buffers_32b(&mut *dec, (*alph_dec).width);
        }

        if ok == 0 {
            return goto_err(dec);
        };

        // Only set here, once we are sure it is valid (to avoid thread races).
        (*alph_dec).vp8l_dec = dec;
        return VP8StatusCode::Vp8StatusOk;

        unsafe fn goto_err(dec: *mut VP8LDecoder) -> VP8StatusCode {
            unsafe {
                // The whole ALPH chunk is available, so SUSPENDED means a truncated stream.
                let status = if (*dec).status == VP8StatusCode::Vp8StatusSuspended {
                    VP8StatusCode::Vp8StatusBitstreamError
                } else {
                    (*dec).status
                };
                VP8LDelete(dec);
                status
            }
        }
    }
}

/// Decodes *at least* 'last_row' rows of alpha. If some of the initial rows are
/// already decoded in previous call(s), it will resume decoding from where it
/// was paused.
/// Returns false in case of bitstream error.
#[must_use]
pub unsafe fn vp8l_decode_alpha_image_stream(alph_dec: *mut ALPHDecoder, last_row: c_int) -> c_int {
    unsafe {
        let dec = (*alph_dec).vp8l_dec;
        debug_assert!(!dec.is_null());
        debug_assert!(last_row <= (*dec).height);

        if (*dec).last_row >= last_row {
            return 1; // done
        }

        if !(*alph_dec).use_8b_decode {
            WebPInitAlphaProcessing();
        }

        // Decode (with special row processing).
        if (*alph_dec).use_8b_decode {
            decode_alpha_data(dec, (*dec).pixels as *mut u8, (*dec).width, (*dec).height, last_row)
        } else {
            decode_image_data(
                dec,
                (*dec).pixels,
                (*dec).width,
                (*dec).height,
                last_row,
                Some(extract_alpha_rows),
            )
        }
    }
}

//------------------------------------------------------------------------------

/// Decodes the image header. Returns false in case of error.
#[must_use]
pub unsafe fn vp8l_decode_header(dec: *mut VP8LDecoder, io: *mut VP8Io) -> c_int {
    unsafe {
        let (mut width, mut height, mut has_alpha) = (0, 0, 0);

        if dec.is_null() {
            return 0;
        }
        if io.is_null() {
            return vp8l_set_error(dec, VP8StatusCode::Vp8StatusInvalidParam);
        }

        (*dec).io = io;
        (*dec).status = VP8StatusCode::Vp8StatusOk;
        vp8l_init_bit_reader(&mut (*dec).br, (*io).data, (*io).data_size);
        if !read_image_info(&mut (*dec).br, &mut width, &mut height, &mut has_alpha) {
            vp8l_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError);
            return goto_error(dec);
        }
        (*dec).state = VP8LDecodeState::ReadDim;
        (*io).width = width;
        (*io).height = height;

        if decode_image_stream(
            width,
            height,
            /* is_level0= */ 1,
            dec,
            /* decoded_data= */ ptr::null_mut(),
        ) == 0
        {
            return goto_error(dec);
        }
        return 1;

        unsafe fn goto_error(dec: *mut VP8LDecoder) -> c_int {
            unsafe {
                vp8l_clear(dec);
                debug_assert!((*dec).status != VP8StatusCode::Vp8StatusOk);
                0
            }
        }
    }
}

/// Decodes an image. It's required to decode the lossless header before calling
/// this function. Returns false in case of error, with updated dec->status.
#[must_use]
pub unsafe fn vp8l_decode_image(dec: *mut VP8LDecoder) -> c_int {
    unsafe {
        if dec.is_null() {
            return 0;
        }

        debug_assert!(!(*dec).hdr.huffman_tables.root.start.is_null());
        debug_assert!(!(*dec).hdr.htree_groups.is_null());
        debug_assert!((*dec).hdr.num_htree_groups > 0);

        let io = (*dec).io;
        debug_assert!(!io.is_null());
        let params = (*io).opaque as *mut WebPDecParams;
        debug_assert!(!params.is_null());

        // Initialization.
        if (*dec).state != VP8LDecodeState::ReadData {
            (*dec).output = (*params).output;
            debug_assert!(!(*dec).output.is_null());

            if webp_io_init_from_options((*params).options, io, WebpCspMode::MODE_BGRA) == 0 {
                vp8l_set_error(dec, VP8StatusCode::Vp8StatusInvalidParam);
                return goto_err(dec);
            }

            if allocate_internal_buffers_32b(&mut *dec, (*io).width) == 0 {
                return goto_err(dec);
            }

            if cfg!(not(feature = "webp_reduce_size")) {
                if (*io).use_scaling != 0 && allocate_and_init_rescaler(&mut *dec, &mut *io) == 0 {
                    return goto_err(dec);
                }
            } else {
                if ((*io).use_scaling != 0) {
                    vp8l_set_error(dec, VP8StatusCode::Vp8StatusInvalidParam);
                    return goto_err(dec);
                }
            }
            if (*io).use_scaling != 0 || webp_is_premultiplied_mode((*(*dec).output).colorspace) {
                // need the alpha-multiply functions for premultiplied output or rescaling
                WebPInitAlphaProcessing();
            }

            if !webp_is_rgb_mode((*(*dec).output).colorspace) {
                WebPInitConvertARGBToYUV();
                if webp_is_alpha_mode((*(*dec).output).colorspace)
                    && !(*(*dec).output).u.yuva.a.is_null()
                {
                    WebPInitAlphaProcessing();
                }
            }
            if (*dec).incremental != 0 {
                if (*dec).hdr.color_cache_size > 0 && (*dec).hdr.saved_color_cache.colors.is_null()
                {
                    if vp8l_color_cache_init(
                        &mut (*dec).hdr.saved_color_cache,
                        (*dec).hdr.color_cache.hash_bits,
                    ) == 0
                    {
                        vp8l_set_error(dec, VP8StatusCode::Vp8StatusOutOfMemory);
                        return goto_err(dec);
                    }
                }
            }
            (*dec).state = VP8LDecodeState::ReadData;
        }

        // Decode.
        if decode_image_data(
            dec,
            (*dec).pixels,
            (*dec).width,
            (*dec).height,
            (*io).crop_bottom,
            Some(process_rows),
        ) == 0
        {
            return goto_err(dec);
        }

        (*params).last_y = (*dec).last_out_row;
        return 1;

        fn goto_err(dec: *mut VP8LDecoder) -> c_int {
            vp8l_clear(dec);
            debug_assert!(unsafe { (*dec).status } != VP8StatusCode::Vp8StatusOk);
            0
        }
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{read_huffman_code, read_huffman_code_lengths, NUM_CODE_LENGTH_CODES};
    use crate::dec::{
        vp8l_check_signature, vp8l_decode_header, vp8l_decode_image, vp8l_get_info, VP8Io,
        VP8LDecoder, VP8LDelete, VP8LNew,
    };
    use crate::utils::{vp8l_init_bit_reader, VP8LBitReader};
    use crate::webp::decode::VP8StatusCode;
    use googletest::prelude::*;
    use std::os::raw::{c_int, c_uchar};

    #[gtest]
    fn test_vp8l_check_signature() -> Result<()> {
        let mut buffer0: [u8; 4] = [0; 4];
        verify_eq!(unsafe { vp8l_check_signature(buffer0.as_ptr(), 0) }, 0)?;
        verify_eq!(unsafe { vp8l_check_signature(buffer0.as_ptr(), 3) }, 0)?;
        buffer0[0] = 0x2f;
        verify_eq!(unsafe { vp8l_check_signature(buffer0.as_ptr(), 4) }, 0)?;
        buffer0[0] = 0x00;
        verify_eq!(unsafe { vp8l_check_signature(buffer0.as_ptr(), 4) }, 0)?;
        let mut buffer1: [u8; 5] = [0; 5];
        verify_eq!(unsafe { vp8l_check_signature(buffer1.as_ptr(), 5) }, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8l_get_info() -> Result<()> {
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        let mut a: c_int = 0;
        let buffer0: [u8; 5] = [0x2f, 0, 0, 0, 0];
        verify_eq!(unsafe { vp8l_get_info(buffer0.as_ptr(), 5, &mut w, &mut h, &mut a) }, 1)?;
        verify_eq!(w, 1)?;
        verify_eq!(h, 1)?;
        verify_eq!(a, 0)?;

        let buffer1: [u8; 5] = [0x2f, 1, 0, 0, 0];
        verify_eq!(unsafe { vp8l_get_info(buffer1.as_ptr(), 5, &mut w, &mut h, &mut a) }, 1)?;
        verify_eq!(w, 2)?;
        verify_eq!(h, 1)?;
        verify_eq!(a, 0)?;

        let buffer2: [u8; 5] = [0x2f, 0, 0x40, 0, 0];
        verify_eq!(unsafe { vp8l_get_info(buffer2.as_ptr(), 5, &mut w, &mut h, &mut a) }, 1)?;
        verify_eq!(w, 1)?;
        verify_eq!(h, 2)?;
        verify_eq!(a, 0)?;

        let buffer3: [u8; 5] = [0x2f, 0, 0, 0, 0x10];
        verify_eq!(unsafe { vp8l_get_info(buffer3.as_ptr(), 5, &mut w, &mut h, &mut a) }, 1)?;
        verify_eq!(w, 1)?;
        verify_eq!(h, 1)?;
        verify_eq!(a, 1)?;

        // check invalid params
        verify_eq!(unsafe { vp8l_get_info(std::ptr::null(), 5, &mut w, &mut h, &mut a) }, 0)?;
        verify_eq!(unsafe { vp8l_get_info(buffer0.as_ptr(), 4, &mut w, &mut h, &mut a) }, 0)?;
        let mut buffer4: [u8; 5] = [0, 0, 0, 0, 0];
        verify_eq!(unsafe { vp8l_get_info(buffer4.as_ptr(), 5, &mut w, &mut h, &mut a) }, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8l_new_delete() -> Result<()> {
        let dec = unsafe { VP8LNew() };
        verify_false!(dec.is_null())?;
        unsafe { VP8LDelete(dec) };
        Ok(())
    }

    #[gtest]
    fn test_vp8l_decode_header_invalid_params() -> Result<()> {
        let dec = unsafe { VP8LNew() };
        verify_false!(dec.is_null())?;
        verify_eq!(unsafe { vp8l_decode_header(dec, std::ptr::null_mut()) }, 0)?;
        unsafe { VP8LDelete(dec) };
        verify_eq!(unsafe { vp8l_decode_header(std::ptr::null_mut(), std::ptr::null_mut()) }, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8l_decode_image_invalid_params() -> Result<()> {
        verify_eq!(unsafe { vp8l_decode_image(std::ptr::null_mut()) }, 0)?;
        Ok(())
    }

    #[gtest]
    fn test_read_huffman_code_lengths_bounds_and_repeat() -> Result<()> {
        // Code length tree: symbols 0 and 16 each have code length 1.
        let mut cl_lengths = [0 as c_int; NUM_CODE_LENGTH_CODES];
        cl_lengths[0] = 1;
        cl_lengths[16] = 1;
        let data: [u8; 4] = [0b0000_1010, 0, 0, 0];
        let mut br = VP8LBitReader::default();
        // SAFETY: `data` is valid for reads of `data.len()` bytes.
        unsafe { vp8l_init_bit_reader(&mut br, data.as_ptr(), data.len()) };
        let mut out = [0 as c_int; 4];
        // SAFETY: `br` was initialized above over `data` and `data` outlives `br`.
        let res = unsafe { read_huffman_code_lengths(&mut br, &cl_lengths, &mut out) };
        verify_eq!(res, Err(VP8StatusCode::Vp8StatusBitstreamError))?;
        Ok(())
    }

    #[gtest]
    fn test_read_huffman_code_simple_oversized_symbol() -> Result<()> {
        // simple_code=1, num_symbols=2, first_len=1-bit (0), second 8-bit symbol=200 (> 40).
        let data: [u8; 4] = [0x83, 0x0c, 0, 0];
        let mut br = VP8LBitReader::default();
        // SAFETY: `data` is valid for reads of `data.len()` bytes.
        unsafe { vp8l_init_bit_reader(&mut br, data.as_ptr(), data.len()) };
        let mut code_lengths = [0 as c_int; 280];
        // SAFETY: `br` was initialized above over `data` (`data` outlives `br`), and `table` is null.
        let res =
            unsafe { read_huffman_code(40, &mut br, &mut code_lengths, std::ptr::null_mut()) };
        verify_that!(res, ok(gt(0)))?;
        verify_eq!(code_lengths[0], 1)?;
        verify_eq!(code_lengths[200], 1)?;
        Ok(())
    }
}
