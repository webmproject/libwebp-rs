// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Bit writing and boolean coder

use crate::utils::{check_size_overflow, webp_safe_free, webp_safe_malloc};
use libc::{c_int, c_void, size_t};
use std::{mem, ptr, slice};

// Note: We match the C implementation which enables 64-bit accumulator on x86_64,
// aarch64, and wasm (including wasm32).
// TODO: Ask code owners in phase 2 if wasm32 should use 64-bit accumulator.
/// Accumulator type.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
))]
pub type Vp8lAtype = u64;
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
)))]
pub type Vp8lAtype = u32;

/// Writing type.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
))]
pub type Vp8lWtype = u32;
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
)))]
pub type Vp8lWtype = u16;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
))]
pub const WSWAP: fn(u32) -> u32 = u32::to_le;
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
)))]
pub const WSWAP: fn(u16) -> u16 = u16::to_le;

/// Size of Vp8lWtype in bytes.
pub const VP8L_WRITER_BYTES: usize = size_of::<Vp8lWtype>();
/// Size of Vp8lWtype in bits.
pub const VP8L_WRITER_BITS: usize = size_of::<Vp8lWtype>() as usize * 8;
/// Size of Vp8lAtype in bits.
pub const VP8L_WRITER_MAX_BITS: usize = size_of::<Vp8lAtype>() as usize * 8;

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct VP8BitWriter {
    /// range-1.
    pub range: i32,
    pub value: i32,
    /// number of outstanding bits
    pub run: c_int,
    /// number of pending bits
    pub nb_bits: c_int,
    /// internal buffer. Re-allocated regularly. Not owned.
    pub buf: *mut u8,
    pub pos: size_t,
    pub max_pos: size_t,
    /// 1 in case of error
    pub error: c_int,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8LBitWriter {
    /// bit accumulator
    pub bits: Vp8lAtype,
    /// number of bits used in accumulator
    pub used: c_int,
    /// start of buffer
    pub buf: *mut u8,
    /// current write position
    pub cur: *mut u8,
    /// end of buffer
    pub end: *mut u8,
    /// After all bits are written (vp8l_bit_writer_finish()), the caller must observe
    /// the state of 'error'. A value of 1 indicates that a memory allocation
    /// failure has happened during bit writing. A value of 0 indicates successful
    /// writing of bits.
    pub error: c_int,
}

//------------------------------------------------------------------------------
// VP8BitWriter

/// # Safety
///
/// The caller must ensure that:
/// - `bw.buf` is either null (in which case `bw.pos == 0` and `bw.max_pos == 0`)
///   or points to an unaliased live buffer previously allocated by
///   `webp_safe_malloc` with at least `bw.pos` readable bytes and at least
///   `bw.max_pos` allocated bytes.
/// - `(bw.pos as u64).checked_add(extra_size as u64)` does not overflow `u64`.
///
/// On returning `true`, `bw.max_pos >= bw.pos + extra_size` and any previous
/// `bw.buf` may have been freed via `webp_safe_free` and replaced.
#[cold]
#[inline(never)]
#[must_use]
pub unsafe fn bit_writer_resize(bw: &mut VP8BitWriter, extra_size: size_t) -> bool {
    let needed_size_64b = (bw.pos as u64).wrapping_add(extra_size as u64);
    let needed_size = needed_size_64b as size_t;
    if needed_size_64b != needed_size as u64 {
        bw.error = 1;
        return false;
    }
    if needed_size <= bw.max_pos {
        return true;
    }
    // If the following line wraps over 32bit, the test just after will catch it.
    let mut new_size: size_t = bw.max_pos.wrapping_mul(2);
    if new_size < needed_size {
        new_size = needed_size;
    }
    if new_size < 1024 {
        new_size = 1024;
    }
    let new_buf = webp_safe_malloc(1u64, new_size);
    if new_buf.is_null() {
        bw.error = 1;
        return false;
    }
    if bw.pos > 0 {
        debug_assert!(!bw.buf.is_null());
        // SAFETY: By `bit_writer_resize`'s `# Safety` contract, `bw.buf` is valid for reading
        // `bw.pos` bytes when `bw.pos > 0`, and `bw.pos as u64 + extra_size as u64` does not
        // overflow `u64`. Combined with the cast-back check above, `needed_size == bw.pos +
        // extra_size >= bw.pos`, so `new_buf` is a fresh non-overlapping allocation of
        // `new_size >= needed_size >= bw.pos` writable bytes returned by `webp_safe_malloc`.
        unsafe {
            ptr::copy_nonoverlapping(bw.buf, new_buf as *mut u8, bw.pos);
        }
    }
    webp_safe_free(bw.buf as *mut c_void);
    bw.buf = new_buf as *mut u8;
    bw.max_pos = new_size;
    true
}

/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation (dereferenceable for `size_of::<VP8BitWriter>()` bytes), and
/// is not concurrently accessed through any alias for the duration of this call.
/// Additionally, `bw.buf` must either be null (with `bw.pos == 0` and
/// `bw.max_pos == 0`) or point to an unaliased live allocation from
/// `webp_safe_malloc` with at least `bw.pos` readable bytes and at least
/// `bw.max_pos` allocated bytes, and `(bw.pos as u64) + (bw.run as u64 + 1)`
/// must not overflow `u64`.
#[cold]
#[inline(never)]
unsafe fn flush(bw: *mut VP8BitWriter) {
    unsafe {
        let s: c_int = 8 + (*bw).nb_bits;
        let bits: i32 = (*bw).value >> s;
        debug_assert!((*bw).nb_bits >= 0);
        (*bw).value -= bits << s;
        (*bw).nb_bits -= 8;
        if (bits & 0xff) != 0xff {
            let mut pos: size_t = (*bw).pos;
            let mut run: c_int = (*bw).run;
            let extra_size: size_t = (run + 1) as size_t;
            if (*bw).max_pos - pos < extra_size {
                if !bit_writer_resize(&mut *bw, extra_size) {
                    return;
                }
            }
            let buf = (*bw).buf;
            if (bits & 0x100) != 0 && pos > 0 {
                // overflow -> propagate carry over pending 0xff's
                *buf.add(pos - 1) += 1;
            }
            if run > 0 {
                let value: u8 = if (bits & 0x100) != 0 { 0x00 } else { 0xff };
                while run > 0 {
                    *buf.add(pos) = value;
                    pos += 1;
                    run -= 1;
                }
                (*bw).run = 0;
            }
            *buf.add(pos) = (bits & 0xff) as u8;
            (*bw).pos = pos + 1;
        } else {
            (*bw).run += 1; // delay writing of bytes 0xff, pending eventual carry.
        }
    }
}

// -----------------------------------------------------------------------------
// renormalization

/// renorm_sizes[i] = 8 - log2(i)
const K_NORM: [u8; 128] = [
    7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
];

/// range = ((range + 1) << kVP8Log2Range[range]) - 1
const K_NEW_RANGE: [u8; 128] = [
    127, 127, 191, 127, 159, 191, 223, 127, 143, 159, 175, 191, 207, 223, 239, 127, 135, 143, 151,
    159, 167, 175, 183, 191, 199, 207, 215, 223, 231, 239, 247, 127, 131, 135, 139, 143, 147, 151,
    155, 159, 163, 167, 171, 175, 179, 183, 187, 191, 195, 199, 203, 207, 211, 215, 219, 223, 227,
    231, 235, 239, 243, 247, 251, 127, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147, 149, 151,
    153, 155, 157, 159, 161, 163, 165, 167, 169, 171, 173, 175, 177, 179, 181, 183, 185, 187, 189,
    191, 193, 195, 197, 199, 201, 203, 205, 207, 209, 211, 213, 215, 217, 219, 221, 223, 225, 227,
    229, 231, 233, 235, 237, 239, 241, 243, 245, 247, 249, 251, 253, 127,
];

/// 256-entry branchless renormalization shift table (0 for range >= 127).
pub const K_NORM_256: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 128 {
        t[i] = K_NORM[i];
        i += 1;
    }
    t
};

/// 256-entry branchless renormalized range table (identity for range >= 127).
pub const K_NEW_RANGE_256: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 128 {
        t[i] = K_NEW_RANGE[i];
        i += 1;
    }
    while i < 256 {
        t[i] = i as u8;
        i += 1;
    }
    t
};

/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation, and is not concurrently accessed through any alias for the
/// duration of this call. Additionally, `bw.buf` must either be null (with
/// `bw.pos == 0` and `bw.max_pos == 0`) or point to an unaliased live
/// allocation from `webp_safe_malloc` with at least `bw.pos` readable bytes and
/// at least `bw.max_pos` allocated bytes, and `(bw.pos as u64) + (bw.run as u64 + 1)`
/// must not overflow `u64`.
pub unsafe fn vp8_put_bit(bw: *mut VP8BitWriter, bit: c_int, prob: c_int) -> c_int {
    unsafe {
        let range = (*bw).range;
        let value = (*bw).value;
        let r_minus_1 = range - 1;
        let split: c_int = (range * prob) >> 8;
        let r_if_1 = r_minus_1 - split;
        let bit_nz = bit != 0;
        let new_r = if bit_nz { r_if_1 } else { split };
        let new_val = value + if bit_nz { split + 1 } else { 0 };
        let r = (new_r as usize) & 0xff;
        let shift = *K_NORM_256.get_unchecked(r);
        (*bw).range = *K_NEW_RANGE_256.get_unchecked(r) as i32;
        (*bw).value = new_val << shift;
        let nb_bits = (*bw).nb_bits + shift as c_int;
        (*bw).nb_bits = nb_bits;
        if nb_bits > 0 {
            // SAFETY: Upheld by `vp8_put_bit`'s `# Safety` contract.
            flush(bw);
        }
    }
    bit
}

/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation, and is not concurrently accessed through any alias for the
/// duration of this call. Additionally, `bw.buf` must either be null (with
/// `bw.pos == 0` and `bw.max_pos == 0`) or point to an unaliased live
/// allocation from `webp_safe_malloc` with at least `bw.pos` readable bytes and
/// at least `bw.max_pos` allocated bytes, and `(bw.pos as u64) + (bw.run as u64 + 1)`
/// must not overflow `u64`.
pub unsafe fn vp8_put_bit_uniform(bw: *mut VP8BitWriter, bit: c_int) -> c_int {
    unsafe {
        let mut range = (*bw).range;
        let mut value = (*bw).value;
        let split: i32 = range >> 1;
        let s1 = split + 1;
        if bit != 0 {
            value += s1;
            range -= s1;
        } else {
            range = split;
        }
        let r = range as u32;
        if r < 127 {
            (*bw).range = K_NEW_RANGE[r as usize] as i32;
            (*bw).value = value << 1;
            let nb_bits = (*bw).nb_bits + 1;
            (*bw).nb_bits = nb_bits;
            if nb_bits > 0 {
                // SAFETY: Upheld by `vp8_put_bit_uniform`'s `# Safety` contract.
                flush(bw);
            }
        } else {
            (*bw).range = range;
            (*bw).value = value;
        }
    }
    bit
}

/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation, and is not concurrently accessed through any alias for the
/// duration of this call.
pub unsafe fn vp8_put_bits(bw: *mut VP8BitWriter, value: u32, nb_bits: c_int) {
    debug_assert!(nb_bits > 0 && nb_bits < 32);
    let mut mask: u32 = 1u32 << (nb_bits - 1);
    while mask != 0 {
        unsafe { vp8_put_bit_uniform(bw, (value & mask != 0) as c_int) };
        mask >>= 1;
    }
}

/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation, and is not concurrently accessed through any alias for the
/// duration of this call.
pub unsafe fn vp8_put_signed_bits(bw: *mut VP8BitWriter, value: c_int, nb_bits: c_int) {
    unsafe {
        if vp8_put_bit_uniform(bw, (value != 0) as c_int) == 0 {
            return;
        }
        if value < 0 {
            vp8_put_bits(
                bw,
                (((-value) << 1) | 1)
                    .try_into()
                    .expect("additive inversion of a negative number will always be positive"),
                nb_bits + 1,
            );
        } else {
            vp8_put_bits(bw, (value << 1).try_into().expect("value is guaranteed to be positive because the value == 0 case and the value < 0 case are handled before this line is reached."), nb_bits + 1);
        }
    }
}

//------------------------------------------------------------------------------

/// Initialize the object. Allocates some initial memory based on expected_size.
///
/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], valid for writes of `size_of::<VP8BitWriter>()` bytes
/// within a single live allocation, and not concurrently accessed through any
/// alias for the duration of this call.
#[must_use]
pub unsafe fn vp8_bit_writer_init(bw: *mut VP8BitWriter, expected_size: size_t) -> c_int {
    unsafe {
        (*bw).range = 255 - 1;
        (*bw).value = 0;
        (*bw).run = 0;
        (*bw).nb_bits = -8;
        (*bw).pos = 0;
        (*bw).max_pos = 0;
        (*bw).error = 0;
        (*bw).buf = ptr::null_mut();
    }
    if expected_size > 0 {
        // SAFETY: By `vp8_bit_writer_init`'s `# Safety` contract, `bw` is non-null, aligned,
        // valid for writes of `size_of::<VP8BitWriter>()` bytes within a single live allocation,
        // and exclusively accessed. All fields of `*bw` were initialized above with `buf = null`,
        // `pos = 0`, and `max_pos = 0`, and `0u64 + expected_size as u64` cannot overflow `u64`.
        c_int::from(unsafe { bit_writer_resize(&mut *bw, expected_size) })
    } else {
        1
    }
}

/// Finalize the bitstream coding. Returns a pointer to the internal buffer.
///
/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation, and is not concurrently accessed through any alias for the
/// duration of this call. Additionally, `bw.buf` must either be null (with
/// `bw.pos == 0` and `bw.max_pos == 0`) or point to an unaliased live
/// allocation from `webp_safe_malloc` with at least `bw.pos` readable bytes and
/// at least `bw.max_pos` allocated bytes, and `(bw.pos as u64) + (bw.run as u64 + 1)`
/// must not overflow `u64`.
pub unsafe fn vp8_bit_writer_finish(bw: *mut VP8BitWriter) -> *mut u8 {
    unsafe {
        vp8_put_bits(bw, 0, 9 - (*bw).nb_bits);
        (*bw).nb_bits = 0; // pad with zeroes
    }
    // SAFETY: Upheld by `vp8_bit_writer_finish`'s `# Safety` contract.
    unsafe { flush(bw) };
    unsafe { (*bw).buf }
}

/// Appends some bytes to the internal buffer. Data is copied.
///
/// # Safety
///
/// The caller must ensure that:
/// - `bw` is non-null, properly aligned for [`VP8BitWriter`], points to an
///   initialized [`VP8BitWriter`] within a single live allocation
///   (dereferenceable for `size_of::<VP8BitWriter>()` bytes), and is not
///   concurrently accessed through any alias for the duration of this call.
/// - `bw.buf` is either null (with `bw.pos == 0` and `bw.max_pos == 0`) or
///   points to an unaliased live allocation from `webp_safe_malloc` with at
///   least `bw.pos` readable bytes and at least `bw.max_pos` allocated bytes.
/// - `(bw.pos as u64).checked_add(size as u64)` does not overflow `u64`.
/// - If `size > 0`, `data` is non-null and valid for reading `size` bytes that
///   do not overlap with `bw` or `bw.buf`.
#[must_use]
pub unsafe fn vp8_bit_writer_append(bw: *mut VP8BitWriter, data: *const u8, size: size_t) -> c_int {
    debug_assert!(!data.is_null());
    if unsafe { (*bw).nb_bits } != -8 {
        return 0; // flush() must have been called
    }
    // SAFETY: By `vp8_bit_writer_append`'s `# Safety` contract, `bw` is non-null, aligned,
    // dereferenceable for `size_of::<VP8BitWriter>()` bytes within a single live allocation,
    // initialized, and exclusively accessed; `bw.buf` is either null with `bw.pos == 0` and
    // `bw.max_pos == 0` or an unaliased live `webp_safe_malloc` allocation with at least `bw.pos`
    // readable bytes and `bw.max_pos` allocated bytes; and `bw.pos as u64 + size as u64` does not
    // overflow `u64`.
    if !unsafe { bit_writer_resize(&mut *bw, size) } {
        return 0;
    }
    if size > 0 {
        // SAFETY: `bit_writer_resize` succeeded with `size > 0`, so `bw.buf` is non-null with
        // `bw.max_pos >= bw.pos + size`, and by `vp8_bit_writer_append`'s `# Safety` contract
        // `data` is valid for reading `size` non-overlapping bytes.
        unsafe {
            ptr::copy_nonoverlapping(data, (*bw).buf.add((*bw).pos), size);
            (*bw).pos += size;
        }
    }
    1
}

/// Release any pending memory and zeroes the object. Not a mandatory call.
/// Only useful in case of error, when the internal buffer hasn't been grabbed!
pub unsafe fn vp8_bit_writer_wipe_out(bw: *mut VP8BitWriter) {
    if !bw.is_null() {
        unsafe {
            webp_safe_free((*bw).buf as *mut c_void);
            *bw = mem::zeroed();
        }
    }
}

/// return approximate write position (in bits)
///
/// # Safety
///
/// The caller must ensure that `bw` is non-null, properly aligned for
/// [`VP8BitWriter`], points to an initialized [`VP8BitWriter`] within a single
/// live allocation, and is not concurrently mutated through any alias for the
/// duration of this call.
#[inline(always)]
pub unsafe fn vp8_bit_writer_pos(bw: *const VP8BitWriter) -> u64 {
    let nb_bits = (8 + unsafe { (*bw).nb_bits }) as u64; // bw->nb_bits is <= 0, note
    (unsafe { (*bw).pos as u64 + (*bw).run as u64 }) * 8 + nb_bits
}

/// Returns a pointer to the internal buffer.
#[inline(always)]
pub unsafe fn vp8_bit_writer_buf(bw: *const VP8BitWriter) -> *mut u8 {
    unsafe { (*bw).buf }
}

/// Returns the size of the internal buffer.
#[inline(always)]
pub unsafe fn vp8_bit_writer_size(bw: *const VP8BitWriter) -> size_t {
    unsafe { (*bw).pos }
}

//------------------------------------------------------------------------------
// VP8LBitWriter

/// This is the minimum amount of size the memory buffer is guaranteed to grow
/// when extra space is needed.
const MIN_EXTRA_SIZE: u64 = 32768;

#[inline(always)]
pub unsafe fn vp8l_bit_writer_num_bytes(bw: *const VP8LBitWriter) -> size_t {
    size_t::try_from(unsafe { (*bw).cur.offset_from((*bw).buf) + (((*bw).used + 7) >> 3) as isize })
        .expect("Invalid VP8LBitWriter state: calculated byte count cannot be negative. This implies 'cur' points before 'buf'.")
}

/// Returns true on success.
#[cold]
#[inline(never)]
#[must_use]
fn vp8l_bit_writer_resize(bw: &mut VP8LBitWriter, extra_size: size_t) -> bool {
    let max_bytes = unsafe { bw.end.offset_from(bw.buf) } as size_t;
    let current_size = unsafe { bw.cur.offset_from(bw.buf) } as size_t;
    let size_required_64b = current_size as u64 + extra_size as u64;
    let size_required = size_required_64b as size_t;
    if size_required as u64 != size_required_64b {
        bw.error = 1;
        return false;
    }
    if max_bytes > 0 && size_required <= max_bytes {
        return true;
    }
    let mut allocated_size = (3 * max_bytes) >> 1;
    if allocated_size < size_required {
        allocated_size = size_required;
    }
    // make allocated size multiple of 1k
    allocated_size = (((allocated_size >> 10) + 1) << 10);
    let allocated_buf: *mut u8 = webp_safe_malloc(1, allocated_size).cast();
    if allocated_buf.is_null() {
        bw.error = 1;
        return false;
    }
    if current_size > 0 {
        unsafe { libc::memcpy(allocated_buf.cast(), bw.buf.cast(), current_size) };
    }
    webp_safe_free(bw.buf.cast());
    bw.buf = allocated_buf;
    bw.end = unsafe { allocated_buf.add(allocated_size) };
    bw.cur = unsafe { allocated_buf.add(current_size) };
    true
}

/// Returns false in case of memory allocation error.
#[must_use]
pub unsafe fn vp8l_bit_writer_init(bw: *mut VP8LBitWriter, expected_size: size_t) -> c_int {
    // SAFETY: `bw` is a valid, writable `*mut VP8LBitWriter`.
    unsafe {
        std::ptr::write(bw, VP8LBitWriter::default());
        c_int::from(vp8l_bit_writer_resize(&mut (*bw), expected_size))
    }
}

/// Returns false in case of memory allocation error.
///
/// # Safety
///
/// The caller must ensure that:
/// - `src` is non-null, properly aligned for [`VP8LBitWriter`], points to an initialized
///   [`VP8LBitWriter`] whose internal cursor invariant (`buf <= cur <= end` within a single
///   allocation) holds, and is not concurrently mutated for the duration of this call.
/// - `dst` is non-null, properly aligned for [`VP8LBitWriter`], points to an initialized
///   [`VP8LBitWriter`] within a single live allocation, does not alias `src`, and is not
///   concurrently accessed through any other pointer or reference for the duration of this call.
#[must_use]
pub unsafe fn vp8l_bit_writer_clone(src: *const VP8LBitWriter, dst: *mut VP8LBitWriter) -> c_int {
    let src = unsafe { &(*src) };
    let dst = unsafe { &mut (*dst) };

    debug_assert!(src.cur >= src.buf && src.cur <= src.end);
    let current_size = unsafe { src.cur.offset_from(src.buf) } as usize;
    dst.cur = dst.buf;
    if !vp8l_bit_writer_resize(dst, current_size) {
        return 0;
    }
    unsafe { libc::memcpy(dst.buf.cast(), src.buf.cast(), current_size) };
    dst.bits = src.bits;
    dst.used = src.used;
    dst.error = src.error;
    dst.cur = unsafe { dst.buf.add(current_size) };
    1
}

/// Release any pending memory and zeroes the object.
pub unsafe fn vp8l_bit_writer_wipe_out(bw: *mut VP8LBitWriter) {
    // SAFETY: `bw` is either null or a valid, writable `*mut VP8LBitWriter`.
    unsafe {
        if !bw.is_null() {
            webp_safe_free((*bw).buf.cast());
            std::ptr::write(bw, VP8LBitWriter::default());
        }
    }
}

/// Resets the cursor of the BitWriter bw to when it was like in bw_init.
///
/// # Safety
///
/// The caller must ensure that:
/// - `bw_init` is non-null, properly aligned for [`VP8LBitWriter`], points to an initialized
///   [`VP8LBitWriter`] whose internal cursor invariant holds, and is not concurrently mutated for
///   the duration of this call.
/// - `bw` is non-null, properly aligned for [`VP8LBitWriter`], points to an initialized
///   [`VP8LBitWriter`] within a single live allocation, does not alias `bw_init`, and is not
///   concurrently accessed through any other pointer or reference for the duration of this call.
pub unsafe fn vp8l_bit_writer_reset(bw_init: *const VP8LBitWriter, bw: *mut VP8LBitWriter) {
    let mut bw = unsafe { &mut (*bw) };
    let bw_init = unsafe { &(*bw_init) };
    bw.bits = bw_init.bits;
    bw.used = bw_init.used;
    bw.cur = unsafe { bw.buf.offset(bw_init.cur.offset_from(bw_init.buf)) };
    debug_assert!(bw.cur <= bw.end);
    bw.error = bw_init.error;
}

/// Swaps the memory held by two BitWriters.
///
/// # Safety
///
/// The caller must ensure that `src` and `dst` are non-null, properly aligned
/// for [`VP8LBitWriter`], each point to a distinct initialized
/// [`VP8LBitWriter`] within a single live allocation (`src != dst`), and are
/// not concurrently accessed through any other pointer or reference for the
/// duration of this call.
pub unsafe fn vp8l_bit_writer_swap(src: *mut VP8LBitWriter, dst: *mut VP8LBitWriter) {
    unsafe {
        mem::swap(src.as_mut().unwrap(), dst.as_mut().unwrap());
    }
}

#[cold]
#[inline(never)]
fn vp8l_bit_writer_grow(bw: &mut VP8LBitWriter) -> bool {
    let extra_size = unsafe { bw.end.offset_from(bw.buf) } as u64 + MIN_EXTRA_SIZE;
    if !check_size_overflow(extra_size) || !vp8l_bit_writer_resize(bw, extra_size as size_t) {
        bw.cur = bw.buf;
        bw.error = 1;
        return false;
    }
    true
}

/// Internal function for VP8LPutBits flushing VP8L_WRITER_BITS bits from the
/// written state.
#[inline(always)]
pub unsafe fn vp8l_put_bits_flush_bits(
    bw: *mut VP8LBitWriter,
    used: *mut c_int,
    bits: *mut Vp8lAtype,
) {
    unsafe {
        let bw = &mut *bw;
        // If needed, make some room by flushing some bits out.
        if bw.cur.add(VP8L_WRITER_BYTES) > bw.end {
            if !vp8l_bit_writer_grow(bw) {
                return;
            }
        }
        *(bw.cur.cast::<Vp8lWtype>()) = ((*bits) as Vp8lWtype).to_le();
        bw.cur = bw.cur.add(VP8L_WRITER_BYTES);
        *bits >>= VP8L_WRITER_BITS;
        *used -= VP8L_WRITER_BITS as c_int;
    }
}

/// PutBits internal function used in the 16 bit Vp8lWtype case.
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
)))]
pub unsafe fn vp8l_put_bits_internal(bw: *mut VP8LBitWriter, mut bits: u32, mut n_bits: c_int) {
    // In the C version, this function was only built if VP8L_WRITER_BITS==16.
    debug_assert!(VP8L_WRITER_BITS == 16);
    let mut lbits = unsafe { (*bw).bits };
    let mut used = unsafe { (*bw).used };
    debug_assert!(n_bits <= VP8L_WRITER_MAX_BITS as c_int);
    if n_bits == 0 {
        return;
    }
    // Special case of overflow handling for 32bit accumulator (2-steps flush).
    if used + n_bits >= VP8L_WRITER_MAX_BITS as c_int {
        // Fill up all the VP8L_WRITER_MAX_BITS so it can be flushed out below.
        let shift = VP8L_WRITER_MAX_BITS as c_int - used;
        lbits |= (bits as Vp8lAtype) << used;
        used = VP8L_WRITER_MAX_BITS as i32;
        n_bits -= shift;
        if shift >= size_of::<u32>() as c_int * 8 {
            // Undefined behavior.
            debug_assert!(shift == size_of::<u32>() as c_int * 8);
            bits = 0;
        } else {
            bits >>= shift;
        }
        debug_assert!(n_bits <= VP8L_WRITER_MAX_BITS as i32);
    }
    // If needed, make some room by flushing some bits out.
    while used >= VP8L_WRITER_BITS as c_int {
        unsafe {
            vp8l_put_bits_flush_bits(bw, &mut used, &mut lbits);
        }
    }
    unsafe {
        (*bw).bits = lbits | ((bits as Vp8lAtype) << used);
        (*bw).used = used + n_bits;
    }
}

/// This function writes bits into bytes in increasing addresses (little endian),
/// and within a byte least-significant-bit first.
/// This function can write up to VP8L_WRITER_MAX_BITS bits in one go, but
/// VP8LBitReader can only read 24 bits max (VP8L_MAX_NUM_BIT_READ).
/// VP8LBitWriter's 'error' flag is set in case of memory allocation error.
#[inline(always)]
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
))]
pub unsafe fn vp8l_put_bits(bw: *mut VP8LBitWriter, bits: u32, n_bits: c_int) {
    if n_bits == 0 {
        return;
    }
    unsafe {
        let bw = &mut *bw;
        let mut used = bw.used;
        let mut lbits = bw.bits;
        if used >= VP8L_WRITER_BITS as c_int {
            if bw.cur.add(VP8L_WRITER_BYTES) > bw.end {
                if !vp8l_bit_writer_grow(bw) {
                    return;
                }
            }
            *(bw.cur.cast::<Vp8lWtype>()) = (lbits as Vp8lWtype).to_le();
            bw.cur = bw.cur.add(VP8L_WRITER_BYTES);
            lbits >>= VP8L_WRITER_BITS;
            used -= VP8L_WRITER_BITS as c_int;
        }
        bw.bits = lbits | ((bits as Vp8lAtype) << used);
        bw.used = used + n_bits;
    }
}

#[inline(always)]
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32",
    target_arch = "wasm64"
)))]
pub unsafe fn vp8l_put_bits(bw: *mut VP8LBitWriter, bits: u32, n_bits: c_int) {
    unsafe {
        vp8l_put_bits_internal(bw, bits, n_bits);
    }
}

//------------------------------------------------------------------------------

/// Finalize the bitstream coding. Returns a pointer to the internal buffer.
pub unsafe fn vp8l_bit_writer_finish(bw: *mut VP8LBitWriter) -> *mut u8 {
    let mut bw = unsafe { &mut (*bw) };
    // flush leftover bits
    if vp8l_bit_writer_resize(bw, ((bw.used + 7) >> 3) as usize) {
        while (bw.used > 0) {
            unsafe { *bw.cur = bw.bits as u8 };
            bw.cur = unsafe { bw.cur.add(1) };
            bw.bits >>= 8;
            bw.used -= 8;
        }
        bw.used = 0;
    }
    bw.buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    // Helper function to get a slice from the VP8BitWriter buffer
    unsafe fn get_bw_slice(bw: &VP8BitWriter) -> &[u8] {
        unsafe { slice::from_raw_parts(vp8_bit_writer_buf(bw), vp8_bit_writer_size(bw)) }
    }

    // Helper function to get a slice from the VP8LBitWriter buffer
    unsafe fn get_lbw_slice(bw: &VP8LBitWriter) -> &[u8] {
        unsafe { slice::from_raw_parts(bw.buf, vp8l_bit_writer_num_bytes(bw)) }
    }

    #[gtest]
    // Basic functionality of appending byte data
    fn test_vp8_bit_writer_append() {
        let mut bw: VP8BitWriter = unsafe { mem::zeroed() };
        let data: [u8; 3] = [1, 5, 19];
        unsafe {
            expect_eq!(vp8_bit_writer_init(&mut bw, 0), 1);
            expect_eq!(vp8_bit_writer_append(&mut bw, data.as_ptr(), 3), 1);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[1, 5, 19]);
            vp8_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    // Checks vp8_put_bit_uniform and vp8_put_bits for basic cases.
    fn test_vp8_put_bits() {
        let mut bw: VP8BitWriter = unsafe { mem::zeroed() };
        unsafe {
            // Test case 0a: PutBitUniform(0)
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bit_uniform(&mut bw, 0);
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[0, 0, 0]);
            vp8_bit_writer_wipe_out(&mut bw);

            // Test case 0b: PutBitUniform(1)
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bit_uniform(&mut bw, 1);
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[128, 0, 0]);
            vp8_bit_writer_wipe_out(&mut bw);

            // vp8_put_bits uses vp8_put_bit_uniform.

            // Test case 1: Put 8 bits of 0
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bits(&mut bw, 0x00, 8);
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[0, 0, 0]);
            vp8_bit_writer_wipe_out(&mut bw);

            // Test case 2: Put 8 bits of 1
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bits(&mut bw, 0xFF, 8);
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[254, 2, 0]);
            vp8_bit_writer_wipe_out(&mut bw);

            // Test case 3: Put 16 bits
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bits(&mut bw, 0x1234, 16);
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[18, 52, 0, 0]);
            vp8_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    fn test_vp8_put_signed_bits() {
        let mut bw: VP8BitWriter = unsafe { mem::zeroed() };
        unsafe {
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_signed_bits(&mut bw, 5, 4); // Positive
            vp8_put_signed_bits(&mut bw, -3, 4); // Negative
            vp8_put_signed_bits(&mut bw, 0, 4); // Zero
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_that!(slice.len(), gt(0));
            vp8_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    // Tests internal buffer flushing logic by writing many bits.
    fn test_vp8l_bit_writer_put_bits_flush() {
        let mut bw: VP8LBitWriter = unsafe { mem::zeroed() };
        unsafe {
            expect_eq!(vp8l_bit_writer_init(&mut bw, 4), 1); // Small initial size

            // Write more bits than can fit in the accumulator to force flushes
            vp8l_put_bits(&mut bw, 0x11111111, 32);
            vp8l_put_bits(&mut bw, 0x22222222, 32);
            vp8l_put_bits(&mut bw, 0x33333333, 32);
            vp8l_put_bits(&mut bw, 0x44, 8);
            vp8l_bit_writer_finish(&mut bw);

            let slice = get_lbw_slice(&bw);
            let expected: [u8; 13] =
                [0x11, 0x11, 0x11, 0x11, 0x22, 0x22, 0x22, 0x22, 0x33, 0x33, 0x33, 0x33, 0x44];
            expect_eq!(slice, &expected);

            vp8l_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    // Checks the behavior of vp8l_bit_writer_finish when 1 to 7 bits are left in the accumulator.
    fn test_vp8l_bit_writer_finish_edge_cases() {
        let mut bw: VP8LBitWriter = unsafe { mem::zeroed() };
        unsafe {
            for i in 1..=7 {
                expect_eq!(vp8l_bit_writer_init(&mut bw, 10), 1);
                vp8l_put_bits(&mut bw, 0xFF, i); // Write i bits (all ones)
                vp8l_bit_writer_finish(&mut bw);
                let slice = get_lbw_slice(&bw);
                expect_eq!(slice, &[255]);
                vp8l_bit_writer_wipe_out(&mut bw);
            }
        }
    }

    #[gtest]
    // Ensures the buffer resizes correctly when a large amount of data is written
    fn test_vp8l_bit_writer_init_resize_write() {
        let mut bw: VP8LBitWriter = unsafe { mem::zeroed() };
        unsafe {
            expect_eq!(vp8l_bit_writer_init(&mut bw, 1), 1); // Very small initial size
            let initial_cap = bw.end.offset_from(bw.buf);

            // Write a large amount of data to force multiple resizes
            for i in 0..1000 {
                vp8l_put_bits(&mut bw, i as u32, 16);
            }
            vp8l_bit_writer_finish(&mut bw);

            let final_cap = bw.end.offset_from(bw.buf);
            expect_that!(final_cap, gt(initial_cap));
            expect_eq!(vp8l_bit_writer_num_bytes(&bw), 2000);
            expect_eq!(bw.error, 0);
            vp8l_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    // Verifies correct byte output for vp8l_put_bits with specific values and bit counts, checking
    // little-endian order.
    fn test_vp8l_bit_writer_put_bits() {
        let mut bw: VP8LBitWriter = unsafe { mem::zeroed() };
        unsafe {
            expect_eq!(vp8l_bit_writer_init(&mut bw, 1024), 1);
            vp8l_put_bits(&mut bw, 0x1234, 16);
            vp8l_put_bits(&mut bw, 0x56, 8);
            vp8l_bit_writer_finish(&mut bw);
            let slice = get_lbw_slice(&bw);
            expect_eq!(slice, &[0x34, 0x12, 0x56]);
            vp8l_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    // Tests the clone, reset, and swap operations on VP8LBitWriter.
    fn test_vp8l_bit_writer_clone_reset_swap() {
        let mut bw1: VP8LBitWriter = unsafe { mem::zeroed() };
        let mut bw2: VP8LBitWriter = unsafe { mem::zeroed() };
        let mut bw3: VP8LBitWriter = unsafe { mem::zeroed() };
        unsafe {
            expect_eq!(vp8l_bit_writer_init(&mut bw1, 16), 1);
            expect_eq!(vp8l_bit_writer_init(&mut bw2, 16), 1);
            expect_eq!(vp8l_bit_writer_init(&mut bw3, 16), 1);

            vp8l_put_bits(&mut bw1, 0x1234, 16);
            vp8l_put_bits(&mut bw2, 0x5678, 16);

            // test clone
            assert_eq!(vp8l_bit_writer_clone(&bw1, &mut bw3), 1);
            vp8l_bit_writer_finish(&mut bw3);
            expect_eq!(get_lbw_slice(&bw3), &[0x34, 0x12]);
            // re-init bw3 for reset test
            vp8l_bit_writer_wipe_out(&mut bw3);
            expect_eq!(vp8l_bit_writer_init(&mut bw3, 16), 1);
            vp8l_put_bits(&mut bw3, 0xabcd, 16);

            // test reset
            vp8l_bit_writer_reset(&bw1, &mut bw2);
            expect_eq!(bw2.bits, bw1.bits);
            expect_eq!(bw2.used, bw1.used);
            let offset1 = bw1.cur.offset_from(bw1.buf);
            let offset2 = bw2.cur.offset_from(bw2.buf);
            expect_eq!(offset1, offset2);

            // test swap
            vp8l_bit_writer_swap(&mut bw1, &mut bw3);
            vp8l_bit_writer_finish(&mut bw1);
            expect_eq!(get_lbw_slice(&bw1), &[0xcd, 0xab]);

            vp8l_bit_writer_finish(&mut bw3);
            expect_eq!(get_lbw_slice(&bw3), &[0x34, 0x12]);

            vp8l_bit_writer_wipe_out(&mut bw1);
            vp8l_bit_writer_wipe_out(&mut bw2);
            vp8l_bit_writer_wipe_out(&mut bw3);
        }
    }

    #[gtest]
    fn test_bit_writer_resize() {
        unsafe {
            let mut bw: VP8BitWriter = mem::zeroed();
            // Test 1: initial resize, max_pos = 0, needed = 10 -> new_size=1024
            let mut res = bit_writer_resize(&mut bw, 10);
            expect_true!(res);
            expect_eq!(bw.max_pos, 1024);
            expect_eq!(bw.error, 0);

            // fill with some data
            for i in 0..10 {
                *bw.buf.add(i) = i as u8;
            }
            bw.pos = 10;

            // Test 2: resize not needed
            res = bit_writer_resize(&mut bw, 500); // 10 + 500 = 510 <= 1024
            expect_true!(res);
            expect_eq!(bw.max_pos, 1024);
            expect_eq!(bw.error, 0);
            for i in 0..10 {
                expect_eq!(*bw.buf.add(i), i as u8);
            }

            // Test 3: resize needed, 2*max_pos is enough and > 1024
            bw.pos = 1000;
            res = bit_writer_resize(&mut bw, 100); // 1000 + 100 = 1100 > 1024
                                                   // new_size=max(2*1024, 1100)=2048
            expect_true!(res);
            expect_eq!(bw.max_pos, 2048);
            expect_eq!(bw.error, 0);
            for i in 0..10 {
                expect_eq!(*bw.buf.add(i), i as u8);
            }

            // Test 4: resize needed, needed_size > 2*max_pos
            bw.pos = 2000;
            res = bit_writer_resize(&mut bw, 3000); // 2000 + 3000 = 5000 > 2048
                                                    // 2*max_pos = 4096. needed_size = 5000.
                                                    // new_size=5000.
            expect_true!(res);
            expect_eq!(bw.max_pos, 5000);
            expect_eq!(bw.error, 0);
            for i in 0..10 {
                expect_eq!(*bw.buf.add(i), i as u8);
            }

            crate::utils::webp_safe_free(bw.buf as *mut libc::c_void);
            bw.buf = std::ptr::null_mut();
            bw.pos = 0;
            bw.max_pos = 0;
        }
    }

    #[gtest]
    fn test_flush() {
        unsafe {
            let mut bw: VP8BitWriter = mem::zeroed();

            // Case 1: Simple flush
            expect_true!(bit_writer_resize(&mut bw, 10));
            bw.nb_bits = 8;
            bw.value = 0x12 << 16;
            bw.run = 0;
            bw.pos = 0;
            flush(&mut bw);
            expect_eq!(*bw.buf.add(0), 0x12);
            expect_eq!(bw.pos, 1);
            expect_eq!(bw.run, 0);
            expect_eq!(bw.nb_bits, 0);

            // Case 2: 0xff byte -> creates a run
            bw.nb_bits = 8;
            bw.value = 0xff << 16;
            bw.run = 0;
            bw.pos = 0;
            flush(&mut bw);
            expect_eq!(bw.pos, 0);
            expect_eq!(bw.run, 1);
            expect_eq!(bw.nb_bits, 0);

            // Case 3: flush byte after a run of 0xff
            bw.nb_bits = 8;
            bw.value = 0x34 << 16;
            bw.run = 1;
            bw.pos = 0;
            flush(&mut bw);
            expect_eq!(get_bw_slice(&bw), &[0xff, 0x34]);
            expect_eq!(bw.pos, 2);
            expect_eq!(bw.run, 0);
            expect_eq!(bw.nb_bits, 0);

            // Case 4: carry propagation
            // buf[0] = 0xfe, pos=1, run=1
            // value = 0x101 -> bits=0x101 -> write 0xff, buf[0] becomes 0xff
            // run=0, buf[1]=0x00, buf[2]=0x01, pos=3
            bw.nb_bits = 8;
            bw.value = 0x101 << 16;
            bw.run = 1;
            bw.pos = 1;
            *bw.buf.add(0) = 0xfe;
            flush(&mut bw);
            expect_eq!(get_bw_slice(&bw), &[0xff, 0x00, 0x01]);
            expect_eq!(bw.pos, 3);
            expect_eq!(bw.run, 0);
            expect_eq!(bw.nb_bits, 0);

            crate::utils::webp_safe_free(bw.buf as *mut libc::c_void);
        }
    }

    #[gtest]
    fn test_vp8_bit_writer_init() {
        unsafe {
            let mut bw: VP8BitWriter = mem::zeroed();

            // Test case 1: expected_size = 0
            let res = vp8_bit_writer_init(&mut bw, 0);
            expect_eq!(res, 1);
            expect_eq!(bw.range, 254);
            expect_eq!(bw.value, 0);
            expect_eq!(bw.run, 0);
            expect_eq!(bw.nb_bits, -8);
            expect_eq!(bw.pos, 0);
            expect_eq!(bw.max_pos, 0);
            expect_eq!(bw.error, 0);
            expect_true!(bw.buf.is_null());

            // Test case 2: expected_size > 0
            let res = vp8_bit_writer_init(&mut bw, 100);
            expect_eq!(res, 1);
            expect_eq!(bw.range, 254);
            expect_eq!(bw.value, 0);
            expect_eq!(bw.run, 0);
            expect_eq!(bw.nb_bits, -8);
            expect_eq!(bw.pos, 0);
            expect_eq!(bw.max_pos, 1024); // bit_writer_resize minimum
            expect_eq!(bw.error, 0);
            expect_false!(bw.buf.is_null());
            crate::utils::webp_safe_free(bw.buf as *mut libc::c_void);
        }
    }

    #[gtest]
    fn test_vp8_bit_writer_wipeout() {
        unsafe {
            let mut bw: VP8BitWriter = mem::zeroed();
            expect_eq!(vp8_bit_writer_init(&mut bw, 100), 1);
            expect_false!(bw.buf.is_null());
            expect_ne!(bw.max_pos, 0);

            vp8_bit_writer_wipe_out(&mut bw);

            expect_eq!(bw.range, 0);
            expect_eq!(bw.value, 0);
            expect_eq!(bw.run, 0);
            expect_eq!(bw.nb_bits, 0);
            expect_eq!(bw.pos, 0);
            expect_eq!(bw.max_pos, 0);
            expect_eq!(bw.error, 0);
            expect_true!(bw.buf.is_null());
        }
    }

    #[gtest]
    fn test_vp8_put_bit_uniform() {
        unsafe {
            let mut bw: VP8BitWriter = mem::zeroed();
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bit_uniform(&mut bw, 1);
            vp8_put_bit_uniform(&mut bw, 0);
            vp8_put_bit_uniform(&mut bw, 1);
            vp8_put_bit_uniform(&mut bw, 1);
            vp8_bit_writer_finish(&mut bw);
            let slice = get_bw_slice(&bw);
            expect_eq!(slice, &[0b10101111, 0b10100000, 0]);
            vp8_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    fn test_vp8_put_bit() {
        unsafe {
            let mut bw: VP8BitWriter = mem::zeroed();
            expect_eq!(vp8_bit_writer_init(&mut bw, 10), 1);
            vp8_put_bit(&mut bw, 1, 128);
            vp8_put_bit(&mut bw, 0, 128);
            vp8_put_bit(&mut bw, 1, 10);
            vp8_put_bit(&mut bw, 1, 200);
            vp8_bit_writer_finish(&mut bw);
            vp8_bit_writer_wipe_out(&mut bw);
        }
    }

    #[gtest]
    fn test_vp8l_bit_writer_resize() -> Result<()> {
        let mut bw: VP8LBitWriter = unsafe { mem::zeroed() };

        // Test 1: initial resize, cur = 0, end = 0, extra_size = 10 -> new_size=32768
        let mut res = unsafe { vp8l_bit_writer_resize(&mut bw, 10) };
        verify_true!(res)?;
        verify_eq!(unsafe { bw.end.offset_from(bw.buf) }, 1024)?;
        verify_eq!(bw.error, 0)?;

        // advance by 10 bytes
        unsafe { bw.cur = bw.cur.add(10) };

        // Test 2: resize not needed
        res = unsafe { vp8l_bit_writer_resize(&mut bw, 500) }; // 10 + 500 = 510 <= 1024
        verify_true!(res)?;
        verify_eq!(unsafe { bw.end.offset_from(bw.buf) }, 1024)?;
        verify_eq!(bw.error, 0)?;

        // Test 3: resize needed, 2*size is enough and > 1024
        unsafe { bw.cur = bw.cur.add(1000) };
        res = unsafe { vp8l_bit_writer_resize(&mut bw, 100) }; // 1000 + 100 = 1100 > 1024
                                                               // new_size=max(2*1024, 1100)=2048
        verify_true!(res)?;
        verify_eq!(unsafe { bw.end.offset_from(bw.buf) }, 2048)?;
        verify_eq!(bw.error, 0)?;

        // Test 4: resize needed, needed_size > 2*size
        unsafe { bw.cur = bw.cur.add(1000) };
        res = unsafe { vp8l_bit_writer_resize(&mut bw, 3000) }; // 2000 + 3000 = 5000 > 2048
                                                                // 2*size = 4096. needed_size =
                                                                // 5000.
                                                                // rounded to 1KiB: new_size=5120.
        verify_true!(res)?;
        verify_eq!(unsafe { bw.end.offset_from(bw.buf) }, 5120)?;
        verify_eq!(bw.error, 0)?;

        unsafe { crate::utils::webp_safe_free(bw.buf.cast()) };

        Ok(())
    }

    #[gtest]
    fn test_vp8l_bit_writer_init() -> Result<()> {
        unsafe {
            let mut bw: VP8LBitWriter = mem::zeroed();

            // Test case 1: expected_size = 0
            let res = vp8l_bit_writer_init(&mut bw, 0);
            verify_eq!(res, 1)?;
            verify_eq!(bw.bits, 0)?;
            verify_eq!(bw.used, 0)?;
            verify_eq!(bw.cur, bw.buf)?;
            verify_eq!(bw.end, bw.buf.add(1024))?;
            verify_eq!(bw.error, 0)?;

            // Test case 2: expected_size > 0
            let res = vp8l_bit_writer_init(&mut bw, 100);
            verify_eq!(res, 1)?;
            verify_eq!(bw.bits, 0)?;
            verify_eq!(bw.used, 0)?;
            verify_eq!(bw.cur, bw.buf)?;
            verify_eq!(bw.end, bw.buf.add(1024))?;
            verify_eq!(bw.error, 0)?;

            // Test case 3: expected_size > 1024
            let res = vp8l_bit_writer_init(&mut bw, 2000);
            verify_eq!(res, 1)?;
            verify_eq!(bw.bits, 0)?;
            verify_eq!(bw.used, 0)?;
            verify_eq!(bw.cur, bw.buf)?;
            verify_eq!(bw.end, bw.buf.add(2048))?;
            verify_eq!(bw.error, 0)?;

            crate::utils::webp_safe_free(bw.buf.cast());

            Ok(())
        }
    }
}
