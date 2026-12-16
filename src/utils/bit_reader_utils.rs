// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Boolean decoder

use crate::utils::{webp_mem_to_uint32, BitsLog2Floor};
use libc::{atexit, c_char, c_int, memcpy, ptrdiff_t, size_t};
use std::ffi::CStr;
use std::ptr;

//------------------------------------------------------------------------------
// Bit-tracing tool

#[derive(Debug, Default)]
pub struct Label {
    label: *const c_char,
    size: c_int,
    count: c_int,
}

#[derive(Debug)]
pub struct LoggedLabels {
    labels: Vec<Label>,
    last_pos: c_int,
    buf_start: *const u8,
    init_done: bool,
    testonly_output: Option<Vec<u8>>,
}

impl LoggedLabels {
    const fn new() -> Self {
        LoggedLabels {
            labels: vec![],
            last_pos: 0,
            buf_start: ptr::null(),
            init_done: false,
            testonly_output: None,
        }
    }

    fn init(&mut self, br: *mut VP8BitReader) {
        self.buf_start = unsafe { (*br).buf };
        self.init_done = true;
    }

    fn capture_stdout(&mut self) {
        self.testonly_output = Some(vec![]);
    }
}

static mut LABELS: LoggedLabels = LoggedLabels::new();

/// # Safety
/// - When the `bittrace` feature is enabled, the libwebp library must be used from a single thread
///   only.
/// - This function must be called through `atexit` only.
///
/// This function should be marked `unsafe` but is not because `atexit` takes a pointer to a safe
/// function.
///
/// This function only needs to be `extern "C"` to be passed to `atexit`.
///
/// This function only needs to be `pub` to be called from tests.
pub extern "C" fn print_bit_traces() {
    let (mut scale, mut units) = (1, "bits");
    if cfg!(feature = "bittrace_bytes") {
        (scale, units) = (8, "bytes");
    }
    // SAFETY:
    // 1. Operation: Creating a mutable reference to a global `LABELS`.
    // 2. Evidence:
    //    - `print_bit_traces` is called at process exit (through `atexit`) after decoding
    //      completes.
    let labels = unsafe { &mut *(&raw mut LABELS) };

    let writer: &mut dyn std::io::Write = match labels.testonly_output.as_mut() {
        Some(buffer) => buffer,
        None => &mut std::io::stdout(),
    };
    writeln!(writer, "=== Bit traces ===").expect("Writing bittrace report failed");
    let total = labels.labels.iter().map(|l| l.size).sum();
    // Avoid dividing by zero.
    let total = std::cmp::max(total, 1);
    for label in labels.labels.iter() {
        let value = (label.size + scale - 1) / scale;
        // SAFETY: `label.label` points to static C string literals passed during bitstream
        // decoding, which remain valid and NUL-terminated for the program duration.
        let name = unsafe { CStr::from_ptr(label.label) };
        debug_assert!(name.count_bytes() < 16);
        writeln!(
            writer,
            "{:16} : {value:6} {units}   \t[{:5.2}%] [count: {:7}]",
            name.to_string_lossy(),
            100.0 * label.size as f32 / total as f32,
            label.count
        )
        .expect("Writing bittrace report failed");
    }
    let total = (total + scale - 1) / scale;
    writeln!(writer, "Total: {total} {units}").expect("Writing bittrace report failed");
}

/// # Safety
/// - When the `bittrace` feature is enabled, the libwebp library must be used from a single thread
///   only.
/// - `br` is a live `VP8BitReader`.
pub unsafe fn bit_trace_impl(br: *mut VP8BitReader, label: *const c_char) {
    // SAFETY:
    // Operation: Creating a mutable reference to a global `LABELS`.
    //
    // Evidence:
    // - libwebp is being used from a single thread only.
    let labels = unsafe { &mut *(&raw mut LABELS) };

    if !labels.init_done {
        labels.init(br);
        unsafe {
            atexit(print_bit_traces);
        }
    }

    // SAFETY: Caller contract guarantees `br` points to a live `VP8BitReader`.
    let br = unsafe { &*br };

    // if there's a too large jump, we've changed partition -> reset counter
    let mut pos: c_int =
        unsafe { (br.buf.offset_from(labels.buf_start) * 8 - br.bits as isize) as c_int };

    if (pos - labels.last_pos).abs() > 32 {
        labels.buf_start = br.buf;
        pos = 0;
        labels.last_pos = 0;
    }

    if br.range >= 0x7f {
        pos += VP8_LOG2_RANGE[(br.range - 0x7f) as usize] as c_int;
    }

    let mut found = false;
    for l in labels.labels.iter_mut() {
        if label == l.label {
            l.label = label;
            l.size += pos - labels.last_pos;
            l.count += 1;
            found = true;
            break;
        }
    }
    if !found {
        labels.labels.push(Label { label, size: pos - labels.last_pos, count: 1 });
    }

    labels.last_pos = pos;
}

/// The `BITTRACE` define from C is translated into 2 features:
/// - `BITTRACE = 0` <=> `bittrace` disabled, `bittrace_bytes` disabled
/// - `BITTRACE = 1` <=> `bittrace` enabled (traces in bits), `bittrace_bytes` disabled
/// - `BITTRACE = 2` <=> `bittrace` enabled, `bittrace_bytes` enabled (traces in bytes)
#[cfg(feature = "bittrace")]
pub fn bit_trace(br: *mut VP8BitReader, label: *const c_char) {
    unsafe { bit_trace_impl(br, label) }
}

/// If bittrace is disabled, this function does nothing.
/// The expectation is that because the function doesn't use the label, Rust can eliminate it
/// completely from the call during LTO, similarly to what was done through macros in C.
#[cfg(not(feature = "bittrace"))]
pub fn bit_trace(_: *mut VP8BitReader, _: *const c_char) {}

#[inline(always)]
pub fn vp8_get(br: *mut VP8BitReader, label: *const c_char) -> u32 {
    vp8_get_value(br, 1, label)
}

// The Boolean decoder needs to maintain infinite precision on the 'value'
// field. However, since 'range' is only 8bit, we only need an active window of
// 8 bits for 'value". Left bits (MSB) gets zeroed and shifted away when
// 'value' falls below 128, 'range' is updated, and fresh bits read from the
// bitstream are brought in as LSB. To avoid reading the fresh bits one by one
// (slow), we cache BITS of them ahead. The total of (BITS + 8) bits must fit
// into a natural register (with type BitT). To fetch BITS bits from bitstream
// we use a type LBitT.
//
// BITS can be any multiple of 8 from 8 to 56 (inclusive).
// Pick values that fit natural register size.

// TODO: b/425837989 - Clarify if we could rely on target_pointer_width == "64" / "32" instead.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm"))]
const BITS: u32 = 56;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm")))]
const BITS: u32 = 24;
// target_pointer_width = "16" was historically not covered by BITS macro definition

//------------------------------------------------------------------------------
// Derived types and constants:
//   BitT = natural register type for storing 'value' (which is BITS+8 bits)
//   LbitT = natural type for memory I/O
//   RangeT = register for 'range' (which is 8bits only)

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm"))]
type BitT = u64;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm")))]
type BitT = u32;
// target_pointer_width = "16" was historically not covered by BITS macro definition

pub(crate) type VP8LocalBitVal = BitT;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm"))]
type LbitT = u64;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm")))]
type LbitT = u32;
// target_pointer_width = "16" was historically not covered by BITS macro definition

type RangeT = u32;

//------------------------------------------------------------------------------
// Bitreader

#[derive(Debug, Clone, Default)]
#[repr(C)]
pub struct VP8BitReader {
    // boolean decoder  (keep the field ordering as is!)
    pub value: BitT,   // current value
    pub range: RangeT, // current range minus 1. In [127, 254] interval.
    pub bits: c_int,   // number of valid bits left
    // read buffer
    pub buf: *const u8,     // next byte to be read
    pub buf_end: *const u8, // end of read buffer
    pub buf_max: *const u8, // max packed-read position on buffer
    pub eof: c_int,         // true if input is exhausted
}

/// Makes sure br->value has at least BITS bits worth of data.
/// C declaration: (VP8BitReader* WEBP_RESTRICT const br)
#[inline(always)]
pub fn vp8_load_new_bytes(/* WEBP_RESTRICT */ br: *mut VP8BitReader) {
    unsafe {
        debug_assert!(!br.is_null() && !(*br).buf.is_null());
        // Read 'BITS' bits at a time if possible.
        if (*br).buf < (*br).buf_max {
            let in_bits = ptr::read_unaligned((*br).buf.cast::<LbitT>());
            (*br).buf = (*br).buf.add((BITS >> 3) as usize);
            let bits: BitT = in_bits.to_be() >> (BitT::BITS - BITS);
            (*br).value = bits | ((*br).value << BITS);
            (*br).bits += BITS as i32;
        } else {
            vp8_load_final_bytes(br); // no need to be inlined
        }
    }
}

/// This is the core of the arithmetic coding decoder.
/// It decodes a single bit from a compressed stream.
/// Read a bit with proba 'prob'. Speed-critical function!
/// C declaration: (VP8BitReader* WEBP_RESTRICT const br, int prob, int prob, const char label[])
#[inline(always)]
pub unsafe fn vp8_get_bit(br: *mut VP8BitReader, prob: c_int, label: *const c_char) -> c_int {
    let bit = unsafe {
        let br = &mut *br;
        let mut range = br.range;
        if br.bits < 0 {
            vp8_load_new_bytes(br);
        }
        let pos = br.bits;
        debug_assert!((0..BitT::BITS as c_int).contains(&pos));
        let split = range.wrapping_mul(prob as RangeT) >> 8;
        let value = br.value.wrapping_shr(pos as u32) as RangeT;
        let bit = value > split;
        let bigsplit = (split.wrapping_add(1) as BitT).wrapping_shl(pos as u32);
        let mut br_val = br.value;
        range = if bit { range.wrapping_sub(split) } else { split.wrapping_add(1) };
        if bit {
            br_val = br_val.wrapping_sub(bigsplit);
        }
        br.value = br_val;
        // range >= 1 here, so | 1 doesn't change the result; it lets LLVM skip the zero check
        // on leading_zeros.
        let shift = 7 ^ BitsLog2Floor(range | 1);
        br.range = range.wrapping_shl(shift as u32).wrapping_sub(1);
        br.bits = pos.wrapping_sub(shift);
        bit as c_int
    };
    bit_trace(br, label);
    bit
}

/// Simplified version of vp8_get_bit() for prob=0x80 (note shift is always 1 here).
/// Returns v if decoded bit is 0, -v otherwise.
/// C declaration: (VP8BitReader* WEBP_RESTRICT const br, int v, int prob, const char label[])
#[inline(always)]
pub fn vp8_get_signed(br: *mut VP8BitReader, v: c_int, label: *const c_char) -> c_int {
    let res = unsafe {
        let br = &mut *br;
        if br.bits < 0 {
            vp8_load_new_bytes(br);
        }
        let pos = br.bits;
        debug_assert!((0..BitT::BITS as c_int).contains(&pos));
        let split = br.range >> 1;
        let value = br.value.wrapping_shr(pos as u32) as RangeT;
        let mask = (split as i32).wrapping_sub(value as i32) >> 31; // -1 or 0
        let umask = mask.cast_unsigned();
        br.bits = pos.wrapping_sub(1);
        // Doing -1 on u32, this is expected to wrap.
        br.range = br.range.wrapping_add(umask as RangeT) | 1;
        br.value = br
            .value
            .wrapping_sub(((split.wrapping_add(1) & umask) as BitT).wrapping_shl(pos as u32));
        (v ^ mask).wrapping_sub(mask)
    };
    bit_trace(br, label);
    res
}

/// Branchless renormalization shift for `new_range` in `1..=255` (0 for `>= 128`).
/// Branchless renormalization shift for `new_range` in `1..=255` (0 for `>= 128`).
/// Extended to 257 entries so `split + 1` (split in `0..=254`) indexes directly with `+1` offset.
const VP8_SHIFT_257: [u8; 257] = {
    let mut t = [0u8; 257];
    t[0] = 7;
    let mut r = 1usize;
    while r < 256 {
        t[r] = (r as u8).leading_zeros() as u8;
        r += 1;
    }
    t
};

/// Branchless renormalized `range - 1` for `new_range` in `1..=255`: `(new_range << shift) - 1`.
/// Extended to 257 entries so `split + 1` (split in `0..=254`) indexes directly with `+1` offset.
const VP8_NEW_RANGE_257: [u8; 257] = {
    let mut t = [0u8; 257];
    t[0] = 127;
    let mut r = 1usize;
    while r < 256 {
        let s = (r as u8).leading_zeros();
        t[r] = ((r << s) - 1) as u8;
        r += 1;
    }
    t
};

/// Cold out-of-line EOF-tail refill for `VP8LocalBitReader` (only invoked in the last 8 bytes).
#[cold]
#[inline(never)]
fn refill_msb_tail(mut value: BitT, mut bits: c_int, br: &mut VP8BitReader) -> (BitT, c_int) {
    if br.buf < br.buf_end {
        // SAFETY: `VP8LocalBitReader::from_br` guarantees `br.buf < br.buf_end` points to a live,
        // readable byte within the bit-reader buffer.
        let byte = unsafe {
            let b = *br.buf;
            br.buf = br.buf.add(1);
            b
        } as BitT;
        value |= byte.wrapping_shl((BITS as c_int - 8 - bits) as u32);
        bits += 8;
    } else if br.eof == 0 {
        bits += 8;
        br.eof = 1;
    } else {
        value = value.wrapping_shr((-bits) as u32);
        bits = 0;
    }
    (value, bits)
}

/// Cold out-of-line refill for `VP8LocalBitReader` (MSB-aligned value representation).
#[cold]
#[inline(never)]
fn refill_msb(mut value: BitT, mut bits: c_int, br: &mut VP8BitReader) -> (BitT, c_int) {
    if br.buf < br.buf_max {
        let in_bits = unsafe {
            let v = ptr::read_unaligned(br.buf.cast::<LbitT>());
            br.buf = br.buf.add((BITS >> 3) as usize);
            v
        };
        let loaded: BitT = in_bits.to_be() >> (BitT::BITS - BITS);
        value |= loaded.wrapping_shl((-bits) as u32);
        bits += BITS as c_int;
        (value, bits)
    } else {
        refill_msb_tail(value, bits, br)
    }
}

/// Register-cached, MSB-aligned local view of `VP8BitReader` for hot entropy-decoding loops.
///
/// Maintains `value == canonical_value << (BITS - bits)` so the active 8-bit window always lives
/// in the top 8 bits of `value` (bits `BITS..(BITS + 8)`), keeping only `(value, range, bits, br)`
/// live in hot loops while deferring buffer refills to cold out-of-line `refill_msb`.
pub struct VP8LocalBitReader<'a> {
    value: BitT,
    range: RangeT,
    bits: c_int,
    br: &'a mut VP8BitReader,
}

impl<'a> VP8LocalBitReader<'a> {
    /// Loads `br`'s state into a local register-cached reader.
    ///
    /// # Safety
    ///
    /// `br` must hold valid internal bit-reader state (as initialized by `vp8_init_bit_reader`)
    /// whose buffer pointers (`buf`, `buf_end`, `buf_max`) remain valid for reads for the entire
    /// lifetime of the returned `VP8LocalBitReader`, with at least `size_of::<LbitT>()` readable
    /// bytes whenever `buf < buf_max`.
    #[inline(always)]
    pub(crate) unsafe fn from_br(br: &'a mut VP8BitReader) -> Self {
        debug_assert!((-7..=BITS as c_int).contains(&br.bits));
        debug_assert!(br.range <= 255);
        let value = br.value.wrapping_shl((BITS as c_int - br.bits) as u32);
        let range = br.range;
        let bits = br.bits;
        Self { value, range, bits, br }
    }

    /// Constructs a local bit reader from register-passed components.
    #[inline(always)]
    pub(crate) fn from_parts(
        value: BitT,
        range: RangeT,
        bits: c_int,
        br: &'a mut VP8BitReader,
    ) -> Self {
        Self { value, range, bits, br }
    }

    /// Packs `(range, bits, res)` into a single `u64` alongside `value` so an out-of-line
    /// `#[inline(never)]` helper can return `(value, packed)` in two GP registers with zero
    /// stack spills.
    #[inline(always)]
    pub(crate) fn into_packed(self, res: c_int) -> (BitT, u64) {
        debug_assert!((-128..=127).contains(&self.bits));
        let packed = ((self.range & 0xff) as u64)
            | (((self.bits as i8 as u8) as u64) << 8)
            | (((res as u32) as u64) << 16);
        (self.value, packed)
    }

    /// Writes the cached state back to the backing `VP8BitReader` in canonical representation.
    #[inline(always)]
    pub(crate) fn write_back(self) {
        self.br.value = self.value.wrapping_shr((BITS as c_int - self.bits) as u32);
        self.br.range = self.range;
        self.br.bits = self.bits;
    }

    /// Returns whether the underlying bit reader has hit EOF.
    #[inline(always)]
    pub(crate) fn eof(&self) -> c_int {
        self.br.eof
    }

    /// Invokes an out-of-line helper passing `(value, range, bits, br, arg)` in registers and
    /// unpacking `(value, packed)` back into `self` without taking `&mut self`'s address.
    #[inline(always)]
    pub(crate) fn call_out_of_line<T>(
        &mut self,
        arg: T,
        f: fn(BitT, RangeT, c_int, &mut VP8BitReader, T) -> (BitT, u64),
    ) -> c_int {
        let (value, packed) = f(self.value, self.range, self.bits, self.br, arg);
        self.value = value;
        self.range = (packed & 0xff) as RangeT;
        self.bits = ((packed >> 8) as u8 as i8) as c_int;
        ((packed >> 16) as u32) as c_int
    }

    #[inline(always)]
    fn refill_if_needed(&mut self) {
        if self.bits < 0 {
            let buf = self.br.buf;
            if buf < self.br.buf_max {
                // SAFETY: `from_br` guarantees at least `size_of::<LbitT>()` readable bytes
                // whenever `buf < buf_max`.
                let in_bits = unsafe {
                    let v = ptr::read_unaligned(buf.cast::<LbitT>());
                    self.br.buf = buf.add((BITS >> 3) as usize);
                    v
                };
                let loaded: BitT = in_bits.to_be() >> (BitT::BITS - BITS);
                self.value |= loaded.wrapping_shl((-self.bits) as u32);
                self.bits += BITS as c_int;
            } else {
                (self.value, self.bits) = refill_msb_tail(self.value, self.bits, self.br);
            }
        }
    }

    /// Decodes a single boolean bit with probability `prob` (bit-exact with `vp8_get_bit`),
    /// branching directly on the decoded bit so control-flow callers (`if`/`while`) skip
    /// `cmov`, `range - split`, `split + 1`, and `value - bigsplit` on the `bit == 0` path.
    /// When `USE_LZCNT` is true, computes renormalization via `leading_zeros() ^ 24`; when false,
    /// uses 257-byte L1-resident LUTs (`VP8_NEW_RANGE_257` / `VP8_SHIFT_257`, 8-cycle range
    /// critical path on `bit == 0` and 9-cycle on `bit == 1`).
    #[inline(always)]
    pub(crate) fn get_bit_branch<const USE_LZCNT: bool>(&mut self, prob: u8) -> bool {
        self.refill_if_needed();
        let range = self.range;
        let v8 = (self.value >> BITS) as RangeT;
        let split = (range * (prob as RangeT)) >> 8;
        if v8 > split {
            let new_range = range.wrapping_sub(split);
            let bigsplit = (split.wrapping_add(1) as BitT) << BITS;
            let value = self.value.wrapping_sub(bigsplit);
            if USE_LZCNT {
                let shift = new_range.leading_zeros() ^ 24;
                self.range = new_range.wrapping_shl(shift).wrapping_sub(1);
                self.value = value.wrapping_shl(shift);
                self.bits = self.bits.wrapping_sub(shift as c_int);
            } else {
                let idx = (new_range as usize) & 0xff;
                // SAFETY: `idx <= 255 < 257`.
                let (shift, next_range) = unsafe {
                    (*VP8_SHIFT_257.get_unchecked(idx) as u32, *VP8_NEW_RANGE_257.get_unchecked(idx) as RangeT)
                };
                self.range = next_range;
                self.value = value.wrapping_shl(shift);
                self.bits = self.bits.wrapping_sub(shift as c_int);
            }
            true
        } else {
            // `range <= 255` and `prob <= 255` implies `split <= 254`, so `split + 1 <= 255`.
            if USE_LZCNT {
                let new_range = split.wrapping_add(1);
                let shift = new_range.leading_zeros() ^ 24;
                self.range = new_range.wrapping_shl(shift).wrapping_sub(1);
                self.value = self.value.wrapping_shl(shift);
                self.bits = self.bits.wrapping_sub(shift as c_int);
            } else {
                let sidx = (split as usize) & 0xff;
                // SAFETY: `sidx <= 255`, so `sidx + 1 <= 256 < 257`.
                let (shift, next_range) = unsafe {
                    (
                        *VP8_SHIFT_257.get_unchecked(sidx + 1) as u32,
                        *VP8_NEW_RANGE_257.get_unchecked(sidx + 1) as RangeT,
                    )
                };
                self.range = next_range;
                self.value = self.value.wrapping_shl(shift);
                self.bits = self.bits.wrapping_sub(shift as c_int);
            }
            false
        }
    }

    /// Decodes a single boolean bit with probability `prob` (bit-exact with `vp8_get_bit`).
    #[inline(always)]
    pub(crate) fn get_bit<const USE_LZCNT: bool>(&mut self, prob: u8) -> c_int {
        self.refill_if_needed();
        let range = self.range;
        let v8 = (self.value >> BITS) as RangeT;
        let split = (range * (prob as RangeT)) >> 8;
        let split_plus_1 = split.wrapping_add(1);
        let bit = v8 > split;
        let new_range = if bit { range.wrapping_sub(split) } else { split_plus_1 };
        let bigsplit = (split_plus_1 as BitT) << BITS;
        if bit {
            self.value = self.value.wrapping_sub(bigsplit);
        }
        if USE_LZCNT {
            let shift = new_range.leading_zeros() ^ 24;
            self.range = new_range.wrapping_shl(shift).wrapping_sub(1);
            self.value = self.value.wrapping_shl(shift);
            self.bits = self.bits.wrapping_sub(shift as c_int);
        } else {
            let idx = (new_range as usize) & 0xff;
            // SAFETY: `idx <= 255 < 257`.
            let (shift, next_range) = unsafe {
                (*VP8_SHIFT_257.get_unchecked(idx) as u32, *VP8_NEW_RANGE_257.get_unchecked(idx) as RangeT)
            };
            self.range = next_range;
            self.value = self.value.wrapping_shl(shift);
            self.bits = self.bits.wrapping_sub(shift as c_int);
        }
        bit as c_int
    }

    /// Simplified version of `get_bit` for `prob = 0x80` (bit-exact with `vp8_get_signed`).
    #[inline(always)]
    pub(crate) fn get_signed(&mut self, v: c_int) -> c_int {
        self.refill_if_needed();
        let range = self.range;
        let split = range >> 1;
        let v8 = (self.value >> BITS) as RangeT;
        let mask = (split as i32).wrapping_sub(v8 as i32) >> 31; // -1 if v8 > split, else 0
        let umask = mask as RangeT;
        self.bits = self.bits.wrapping_sub(1);
        self.range = range.wrapping_add(umask) | 1;
        let sub = ((split.wrapping_add(1) & umask) as BitT) << BITS;
        self.value = self.value.wrapping_sub(sub).wrapping_shl(1);
        (v ^ mask).wrapping_sub(mask)
    }
}

/// Alternative implementation of vp8_get_bit for specific platforms (slow SSE3).
/// C declaration: (VP8BitReader* WEBP_RESTRICT const br, int prob, int prob, const char label[])
#[inline(always)]
pub unsafe fn vp8_get_bit_alt(br: *mut VP8BitReader, prob: c_int, label: *const c_char) -> c_int {
    // Comment copied from the C implementation, might not be true anymore in Rust:
    // Don't move this declaration! It makes a big speed difference to store
    // 'range' *before* calling vp8_load_new_bytes(), even if this function doesn't
    // alter br->range value.
    let mut range = unsafe { (*br).range };
    if unsafe { (*br).bits } < 0 {
        vp8_load_new_bytes(br);
    }
    {
        let pos = unsafe { (*br).bits };
        let split = (range * prob as RangeT >> 8);
        let value = (unsafe { (*br).value } >> pos) as RangeT;
        // Don't use 'let bit = (value > split);", it was slower in C.
        let bit = if value > split {
            range -= split + 1;
            unsafe {
                (*br).value -= ((split + 1) as BitT) << pos;
            }
            1
        } else {
            range = split;
            0
        };
        if range <= 0x7e {
            let shift = VP8_LOG2_RANGE[range as usize] as c_int;
            range = VP8_NEW_RANGE[range as usize] as RangeT;
            unsafe {
                (*br).bits -= shift;
            }
        }
        unsafe {
            (*br).range = range;
        }
        bit_trace(br, label);
        return bit;
    }
}

//------------------------------------------------------------------------------
// VP8BitReader

/// Sets the working read buffer.
pub fn vp8_bit_reader_set_buffer(br: *mut VP8BitReader, start: *const u8, size: size_t) {
    debug_assert!(!start.is_null());
    unsafe {
        (*br).buf = start;
        (*br).buf_end = start.add(size);
        (*br).buf_max = if size >= size_of::<LbitT>() {
            start.add(size - size_of::<LbitT>() + 1)
        } else {
            start
        };
    }
}

/// Initialize the bit reader and the boolean decoder.
/// Returns 0 in case of error.
#[must_use]
pub unsafe fn vp8_init_bit_reader(br: *mut VP8BitReader, start: *const u8, size: size_t) -> c_int {
    debug_assert!(!br.is_null());
    debug_assert!(!start.is_null());
    debug_assert!(size < (1 << 31)); // limit ensured by format and upstream checks
    unsafe {
        (*br).range = 255 - 1;
        (*br).value = 0;
        (*br).bits = -8; // to load the very first 8bits
        (*br).eof = 0;
    }
    vp8_bit_reader_set_buffer(br, start, size);
    vp8_load_new_bytes(br);
    // RFC 6386 Section 7.2:
    // https://datatracker.ietf.org/doc/html/rfc6386#section-7.2
    // "the condition Value < Range is maintained at all times by the decoder.
    // In particular, the bits shifted out of value as it is doubled are always
    // zero."
    // Here br->range stores Range - 1 (initially 254), so the initial 8-bit
    // value must be <= br->range (i.e. start[0] != 0xff).
    unsafe { (((*br).value >> (*br).bits) <= (*br).range as BitT) as c_int }
}

/// Update internal pointers to displace the byte buffer by the
/// relative offset 'offset'.
pub fn vp8_remap_bit_reader(br: *mut VP8BitReader, offset: ptrdiff_t) {
    unsafe {
        if (!(*br).buf.is_null()) {
            (*br).buf = (*br).buf.offset(offset);
            (*br).buf_end = (*br).buf_end.offset(offset);
            (*br).buf_max = (*br).buf_max.offset(offset);
        }
    }
}

const VP8_LOG2_RANGE: [u8; 128] = [
    7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
];

/// range = ((range + 1) << VP8_LOG2_RANGE[range]) - 1
const VP8_NEW_RANGE: [u8; 128] = [
    127, 127, 191, 127, 159, 191, 223, 127, 143, 159, 175, 191, 207, 223, 239, 127, 135, 143, 151,
    159, 167, 175, 183, 191, 199, 207, 215, 223, 231, 239, 247, 127, 131, 135, 139, 143, 147, 151,
    155, 159, 163, 167, 171, 175, 179, 183, 187, 191, 195, 199, 203, 207, 211, 215, 219, 223, 227,
    231, 235, 239, 243, 247, 251, 127, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147, 149, 151,
    153, 155, 157, 159, 161, 163, 165, 167, 169, 171, 173, 175, 177, 179, 181, 183, 185, 187, 189,
    191, 193, 195, 197, 199, 201, 203, 205, 207, 209, 211, 213, 215, 217, 219, 221, 223, 225, 227,
    229, 231, 233, 235, 237, 239, 241, 243, 245, 247, 249, 251, 253, 127,
];

/// Special case for the tail byte-reading.
pub fn vp8_load_final_bytes(br: *mut VP8BitReader) {
    unsafe {
        debug_assert!(!br.is_null() && !(*br).buf.is_null());
        // Only read 8bits at a time
        if (*br).buf < (*br).buf_end {
            (*br).bits += 8;
            (*br).value = (*(*br).buf) as BitT | ((*br).value << 8);
            (*br).buf = (*br).buf.add(1);
        } else if (*br).eof == 0 {
            (*br).value <<= 8;
            (*br).bits += 8;
            (*br).eof = 1;
        } else {
            (*br).bits = 0; // This is to avoid undefined behaviour with shifts.
        }
    }
}

//------------------------------------------------------------------------------
// Higher-level calls

/// Returns the next value made of 'bits' bits
#[inline(always)]
pub fn vp8_get_value(br: *mut VP8BitReader, mut bits: c_int, label: *const c_char) -> u32 {
    let mut v = 0;
    while bits > 0 {
        bits -= 1;
        v |= (unsafe { vp8_get_bit(br, 0x80, label) } as u32) << bits;
    }
    v
}

/// Returns the next value with sign-extension.
#[inline(always)]
pub unsafe fn vp8_get_signed_value(
    br: *mut VP8BitReader,
    bits: c_int,
    label: *const c_char,
) -> i32 {
    let value = vp8_get_value(br, bits, label) as c_int;
    if vp8_get_value(br, 1, label) != 0 {
        -value
    } else {
        value
    }
}

// -----------------------------------------------------------------------------
// VP8LBitReader
// Bitreader for lossless format

/// Number of bytes needed to store VP8L_WBITS bits.
const VP8L_LOG8_WBITS: size_t = 4;

const VP8L_USE_FAST_LOAD: bool = cfg!(any(
    target_arch = "arm",
    target_arch = "aarch64",
    target_arch = "x86",
    target_arch = "x86_64",
    target_family = "wasm"
));

/// Maximum number of bits (inclusive) the bit-reader can handle.
pub const VP8L_MAX_NUM_BIT_READ: usize = 24;

pub const VP8L_LBITS: u32 = 64; // Number of bits prefetched (= bit-size of Vp8lValT).
pub const VP8L_WBITS: u32 = 32; // Minimum number of bytes ready after VP8LFillBitWindow.

pub type Vp8lValT = u64; // right now, this bit-reader can only use 64bit.

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct VP8LBitReader {
    pub val: Vp8lValT,  // pre-fetched bits
    pub buf: *const u8, // input byte buffer
    pub len: size_t,    // buffer length
    pub pos: size_t,    // byte position in buf
    pub bit_pos: c_int, // current bit-reading position in val
    pub eos: c_int,     // true if a bit was read past the end of buffer
}

#[unsafe(export_name = prefix!(VP8LInitBitReader))]
pub unsafe extern "C" fn vp8l_init_bit_reader(
    br: *mut VP8LBitReader,
    start: *const u8,
    mut length: size_t,
) {
    debug_assert!(!br.is_null());
    let br = unsafe { &mut *br };
    debug_assert!(start != ptr::null());
    debug_assert!(length < 0xfffffff8); // can't happen with a RIFF chunk.

    br.buf = start;
    br.len = length;
    br.bit_pos = 0;
    br.eos = 0;

    if length > size_of::<Vp8lValT>() {
        length = size_of::<Vp8lValT>();
    }
    let mut value: Vp8lValT = 0;
    for i in 0..length {
        value |= unsafe { (*start.add(i) as Vp8lValT) } << (8 * i);
    }
    br.val = value;
    br.pos = length;
}

/// Sets a new data buffer.
pub fn vp8l_bit_reader_set_buffer(br: &mut VP8LBitReader, buffer: *const u8, length: size_t) {
    debug_assert!(buffer != ptr::null());
    debug_assert!(length < 0xfffffff8); // can't happen with a RIFF chunk.
    br.buf = buffer;
    br.len = length;
    // 'pos' > 'len' should be considered a param error.
    br.eos = c_int::from((br.pos > br.len) || vp8l_is_end_of_stream(br));
}

/// Return the prefetched bits, so they can be looked up.
#[inline(always)]
pub fn vp8l_prefetch_bits(br: &VP8LBitReader) -> u32 {
    br.val.wrapping_shr(br.bit_pos as u32) as u32
}

/// Returns true if there was an attempt at reading bit past the end of
/// the buffer. Doesn't set br->eos flag.
#[inline(always)]
pub fn vp8l_is_end_of_stream(br: &VP8LBitReader) -> bool {
    debug_assert!(br.pos <= br.len);
    br.eos != 0 || ((br.pos == br.len) && (br.bit_pos > VP8L_LBITS as c_int))
}

#[cold]
#[inline(never)]
fn vp8l_set_end_of_stream(br: &mut VP8LBitReader) {
    br.eos = 1;
    br.bit_pos = 0; // To avoid undefined behaviour with shifts.
}

/// If not at EOS, reload up to VP8L_LBITS byte-by-byte.
#[cold]
#[inline(never)]
fn vp8l_shift_bytes(br: &mut VP8LBitReader) {
    while br.bit_pos >= 8 && br.pos < br.len {
        br.val >>= 8;
        br.val |= unsafe { (*br.buf.add(br.pos) as Vp8lValT) << (VP8L_LBITS - 8) };
        br.pos += 1;
        br.bit_pos -= 8;
    }
    if vp8l_is_end_of_stream(br) {
        vp8l_set_end_of_stream(br);
    }
}

/// Cold out-of-line slow path for `vp8l_fill_bit_window` that passes and returns
/// bit-reader state purely by value in registers (6 scalar args, 2 scalar u64
/// returns). Avoiding a `&mut VP8LBitReader` pointer escape lets LLVM SROA keep
/// local bit-reader copies (such as `lbr` in `decode_literals`) entirely in
/// registers and hoist `buf`/`len` out of hot decode loops.
#[cold]
#[inline(never)]
fn vp8l_fill_bit_window_slow(
    val: Vp8lValT,
    buf: *const u8,
    len: size_t,
    pos: size_t,
    bit_pos: c_int,
    eos: c_int,
) -> (Vp8lValT, u64) {
    let mut tmp = VP8LBitReader { val, buf, len, pos, bit_pos, eos };
    vp8l_shift_bytes(&mut tmp);
    let pos_delta = (tmp.pos - pos) as u64;
    let packed = (tmp.bit_pos as u32 as u64)
        | ((pos_delta & 0x7fff_ffff) << 32)
        | (u64::from(tmp.eos != 0) << 63);
    (tmp.val, packed)
}

/// For jumping over a number of bits in the bit stream when accessed with
/// vp8l_prefetch_bits and vp8l_fill_bit_window.
/// This function does *not* set br->eos, since it's speed-critical.
/// Use with extreme care!
#[inline(always)]
pub fn vp8l_set_bit_pos(br: &mut VP8LBitReader, val: c_int) {
    br.bit_pos = val;
}

/// Advances the read buffer by 4 bytes to make room for reading next 32 bits.
/// Speed critical, but infrequent part of the code can be non-inlined.
#[cold]
#[inline(never)]
pub fn vp8l_do_fill_bit_window(br: *mut VP8LBitReader) {
    debug_assert!(!br.is_null());
    unsafe {
        let br = &mut *br;
        debug_assert!(br.bit_pos >= VP8L_WBITS as c_int);
        if VP8L_USE_FAST_LOAD {
            // Fast load.
            if br.pos + size_of::<Vp8lValT>() < br.len {
                br.val >>= VP8L_WBITS;
                br.bit_pos -= VP8L_WBITS as c_int;
                br.val |= (webp_mem_to_uint32(br.buf.add(br.pos)).to_le() as Vp8lValT)
                    << (VP8L_LBITS - VP8L_WBITS);
                br.pos += VP8L_LOG8_WBITS;
                return;
            }
        }
        // Slow path.
        vp8l_shift_bytes(br);
    }
}

/// Reads the specified number of bits from read buffer.
/// Flags an error in case end_of_stream or n_bits is more than the allowed limit
/// of VP8L_MAX_NUM_BIT_READ (inclusive).
/// Flags 'eos' if this read attempt is going to cross the read buffer.
#[inline]
#[unsafe(export_name = prefix!(VP8LReadBits))]
pub unsafe extern "C" fn vp8l_read_bits(br: *mut VP8LBitReader, n_bits: c_int) -> u32 {
    debug_assert!(!br.is_null());
    debug_assert!(n_bits >= 0);
    unsafe {
        let br = &mut *br;
        // Flag an error if end_of_stream or n_bits is more than allowed limit.
        if br.eos == 0 && (n_bits as u32) <= VP8L_MAX_NUM_BIT_READ as u32 {
            let val: u32 = vp8l_prefetch_bits(br) & ((1u32 << (n_bits as u32)) - 1);
            let new_bits: c_int = br.bit_pos + n_bits;
            if VP8L_USE_FAST_LOAD
                && br.pos < br.len.saturating_sub(size_of::<Vp8lValT>() - 1)
                && (new_bits as u32) < VP8L_LBITS
            {
                let shift_bits = (new_bits & !7) as u32;
                if shift_bits != 0 {
                    let next = u64::from_le(ptr::read_unaligned(br.buf.add(br.pos).cast::<u64>()));
                    br.val = (br.val >> shift_bits) | (next << (VP8L_LBITS - shift_bits));
                    br.pos += (shift_bits >> 3) as usize;
                    br.bit_pos = new_bits & 7;
                } else {
                    br.bit_pos = new_bits;
                }
            } else {
                br.bit_pos = new_bits;
                vp8l_shift_bytes(br);
            }
            val
        } else {
            vp8l_set_end_of_stream(br);
            0
        }
    }
}

/// Advances the read buffer by 4 bytes to make room for reading next 32 bits.
/// The common fast path is inlined; the near-end-of-buffer fallback is handled
/// by the non-inlined by-value `vp8l_fill_bit_window_slow`.
///
/// # Safety
///
/// `br` must be a valid, non-null pointer to an initialized `VP8LBitReader`
/// that is not aliased for the duration of the call, and `br.buf` must be
/// valid for reads of `br.len` bytes with `br.pos <= br.len`.
#[inline(always)]
pub unsafe fn vp8l_fill_bit_window(br: *mut VP8LBitReader) {
    unsafe {
        let br = &mut *br;
        if br.bit_pos >= VP8L_WBITS as c_int {
            if VP8L_USE_FAST_LOAD && br.pos < br.len.saturating_sub(size_of::<Vp8lValT>()) {
                br.val = (br.val >> VP8L_WBITS)
                    | ((webp_mem_to_uint32(br.buf.add(br.pos)).to_le() as Vp8lValT)
                        << (VP8L_LBITS - VP8L_WBITS));
                br.bit_pos -= VP8L_WBITS as c_int;
                br.pos += VP8L_LOG8_WBITS;
            } else {
                let (val, packed) = vp8l_fill_bit_window_slow(
                    br.val, br.buf, br.len, br.pos, br.bit_pos, br.eos,
                );
                br.val = val;
                br.bit_pos = packed as u32 as c_int;
                br.pos += ((packed >> 32) & 0x7fff_ffff) as size_t;
                br.eos = (packed >> 63) as c_int;
            }
        }
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {

    use crate::utils::bit_reader_utils::{BITS, LABELS};
    use crate::utils::{
        bit_trace_impl, print_bit_traces, vp8_bit_reader_set_buffer, vp8_get_bit, vp8_get_bit_alt,
        vp8_get_signed, vp8_get_signed_value, vp8_get_value, vp8_init_bit_reader,
        vp8_load_new_bytes, vp8_remap_bit_reader, vp8l_do_fill_bit_window, LoggedLabels,
        VP8BitReader, VP8LBitReader,
    };

    use googletest::prelude::*;
    use libc::c_int;
    use std::ptr;
    use std::sync::RwLock;

    // When testing bittrace functionality, we need to be sure that only one VP8BitReader is
    // logging information.
    // So all tests using VP8BitReader must take this lock in read mode.
    // The test(s) validating bittrace must take this lock in write mode.
    // This only matters when building with --define=bittrace=true, which is not the default.
    // So this can easily be broken without anybody noticing.
    static BITTRACE_LOCK: RwLock<()> = RwLock::new(());

    #[gtest]
    fn test_vp8_init_bit_reader() -> Result<()> {
        // This test is not very useful on its own, because there's not much invariant to test.
        // Many fields depend on the architecture (32 vs. 64 bits): value, bits, buf, buf_max
        // In the end we would rather need tests that focus on the output of the higher level
        // calls after calling vp8_init_bit_reader.
        let lock = BITTRACE_LOCK.read().unwrap();
        let buf = [
            00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10,
        ];
        let mut br = VP8BitReader {
            value: 0,
            range: 0,
            bits: 0,
            buf: ptr::null(),
            buf_end: ptr::null(),
            buf_max: ptr::null(),
            eof: 0,
        };

        // aligned
        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, &buf as *const u8, buf.len()) }, 1)?;

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf as *const u8).add(buf.len()) })?;
        verify_eq!(br.eof, 0)?;

        // unaligned
        verify_eq!(
            unsafe { vp8_init_bit_reader(&mut br, (&buf as *const u8).add(1), buf.len() - 1) },
            1
        )?;

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf as *const u8).add(buf.len()) })?;
        verify_eq!(br.eof, 0)?;

        // < 4 bytes buffer always ends up with br.buf_max == buf
        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, &buf as *const u8, 3) }, 1)?;

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_max, &buf as *const u8)?;
        verify_eq!(br.buf_end, unsafe { (&buf as *const u8).add(3) })?;
        verify_eq!(br.eof, 0)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_bit_reader_set_buffer() -> Result<()> {
        // This test is not very useful on its own, because there's not much invariant to test.
        // Many fields depend on the architecture (32 vs. 64 bits): value, bits, buf, buf_max
        // In the end we would rather need tests that focus on the output of the higher level
        // calls after calling vp8_bit_reader_set_buffer.
        let lock = BITTRACE_LOCK.read().unwrap();
        let buf1 = [
            0x00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10,
        ];
        let buf2 = [
            0x10u8, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
            0x1e, 0x1f, 0x20,
        ];
        let mut br = VP8BitReader {
            value: 0,
            range: 0,
            bits: 0,
            buf: ptr::null(),
            buf_end: ptr::null(),
            buf_max: ptr::null(),
            eof: 0,
        };

        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, &buf1 as *const u8, buf1.len()) }, 1)?;

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf1 as *const u8).add(buf1.len()) })?;
        verify_eq!(br.eof, 0)?;

        vp8_bit_reader_set_buffer(&mut br, &buf2 as *const u8, buf1.len());

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf2 as *const u8).add(buf1.len()) })?;
        verify_eq!(br.eof, 0)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_remap_bit_reader() -> Result<()> {
        // This test is not very useful on its own, because there's not much invariant to test.
        // Many fields depend on the architecture (32 vs. 64 bits): value, bits, buf, buf_max
        // In the end we would rather need tests that focus on the output of the higher level
        // calls after calling vp8_remap_bit_reader.
        let lock = BITTRACE_LOCK.read().unwrap();
        let buf = [
            00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10,
        ];
        let mut br = VP8BitReader {
            value: 0,
            range: 0,
            bits: 0,
            buf: ptr::null(),
            buf_end: ptr::null(),
            buf_max: ptr::null(),
            eof: 0,
        };

        // Remapping a BitReader with buf == null does nothing.
        vp8_remap_bit_reader(&mut br, 6);
        verify_eq!(br.value, 0)?;
        verify_eq!(br.range, 0)?;
        verify_eq!(br.bits, 0)?;
        verify_eq!(br.buf, ptr::null())?;
        verify_eq!(br.buf_end, ptr::null())?;
        verify_eq!(br.buf_max, ptr::null())?;
        verify_eq!(br.eof, 0)?;

        verify_eq!(unsafe { vp8_init_bit_reader(&mut br, &buf as *const u8, 10) }, 1)?;

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf as *const u8).add(10) })?;
        verify_eq!(br.eof, 0)?;

        vp8_remap_bit_reader(&mut br, 6);

        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf as *const u8).add(16) })?;
        verify_eq!(br.eof, 0)?;

        // Remapping with negative offset works.
        vp8_remap_bit_reader(&mut br, -5);
        verify_eq!(br.range, 254)?;
        verify_eq!(br.buf_end, unsafe { (&buf as *const u8).add(11) })?;
        verify_eq!(br.eof, 0)?;

        Ok(())
    }

    #[gtest]
    fn test_vp8_load_new_bytes() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // It doesn't represent the expected usage of the functions (br.value and br.bits would
        // typically be updated as the read bytes are used).
        let lock = BITTRACE_LOCK.read().unwrap();
        let buf = [
            00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10,
        ];
        // Number of bytes that can be read packed by BITS bits.
        let packed = buf.len() - (buf.len() % (BITS >> 3) as usize);
        let mut br = VP8BitReader {
            value: 0,
            range: 0,
            bits: 0,
            buf: &buf as *const u8,
            buf_end: unsafe { (&buf as *const u8).add(buf.len()) },
            buf_max: unsafe { (&buf as *const u8).add(packed) },
            eof: 0,
        };

        // On 64-bits platforms, read 7 bytes at a time.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm"))]
        {
            // We read 7 bytes (56 bits) at a time for the first 2 reads.
            vp8_load_new_bytes(&mut br);
            verify_eq!(br.value, 0x00010203040506)?;
            verify_eq!(br.bits, 56)?;
            verify_eq!(br.eof, 0)?;
            vp8_load_new_bytes(&mut br);
            verify_eq!(br.value, 0x060708090a0b0c0d)?;
            verify_eq!(br.bits, 112)?;
            verify_eq!(br.eof, 0)?;

            // Then 1 byte (8 bits) at a time for the next 3 reads.
            vp8_load_new_bytes(&mut br);
            verify_eq!(br.value, 0x0708090a0b0c0d0e)?;
            verify_eq!(br.bits, 120)?;
            verify_eq!(br.eof, 0)?;
            vp8_load_new_bytes(&mut br);
            verify_eq!(br.value, 0x08090a0b0c0d0e0f)?;
            verify_eq!(br.bits, 128)?;
            verify_eq!(br.eof, 0)?;
            vp8_load_new_bytes(&mut br);
            verify_eq!(br.value, 0x090a0b0c0d0e0f10)?;
            verify_eq!(br.bits, 136)?;
            verify_eq!(br.eof, 0)?;

            // The next read returns one byte 0 and sets EOF.
            vp8_load_new_bytes(&mut br);
            verify_eq!(br.value, 0x0a0b0c0d0e0f1000)?;
            verify_eq!(br.bits, 144)?;
            verify_eq!(br.eof, 1)?;
        }

        // On 32-bits platforms, read 3 bytes at a time.
        // This code has not been validated at the time of writing due to the impossibility to run
        // rust code on arch other than x86_64 and aarch64.
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_family = "wasm")))]
        {
            // We read 3 bytes (24 bits) at a time for the first 5 reads.
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x000102)?;
            verify_eq!(br.bits, 24)?;
            verify_eq!(br.eof, 0)?;
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x02030405)?;
            verify_eq!(br.bits, 48)?;
            verify_eq!(br.eof, 0)?;
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x05060708)?;
            verify_eq!(br.bits, 72)?;
            verify_eq!(br.eof, 0)?;
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x08090a0b)?;
            verify_eq!(br.bits, 96)?;
            verify_eq!(br.eof, 0)?;
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x0b0c0d0e)?;
            verify_eq!(br.bits, 120)?;
            verify_eq!(br.eof, 0)?;

            // Then 1 byte (8 bits) at a time for the next 2 reads.
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x0c0d0e0f)?;
            verify_eq!(br.bits, 128)?;
            verify_eq!(br.eof, 0)?;
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x0d0e0f10)?;
            verify_eq!(br.bits, 136)?;
            verify_eq!(br.eof, 0)?;

            // The next read returns one byte 0 and sets EOF.
            unsafe { vp8_load_new_bytes(&mut br) };
            verify_eq!(br.value, 0x0e0f1000)?;
            verify_eq!(br.bits, 144)?;
            verify_eq!(br.eof, 1)?;
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_get_bit() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // It doesn't accurately represent the expected usage nor clearly test
        // some particular identified properties.
        let lock = BITTRACE_LOCK.read().unwrap();
        let buf = [
            00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10,
        ];
        // Number of bytes that can be read packed by BITS bits.
        let packed = buf.len() - (buf.len() % (BITS >> 3) as usize);

        struct TestCase {
            name: String,
            // Probability of the bit 0.
            proba: c_int,
            // List of bits that should have the value `val` (the others are expected to have the
            // opposite value).
            bits: Vec<usize>,
            val: c_int,
        }

        // vp8_get_bit and vp8_get_bit_alt should both behave exactly the same.
        for get_bit in [vp8_get_bit, vp8_get_bit_alt] {
            for tc in [
                TestCase {
                    name: String::from("Proba = 1, we surely get a 0"),
                    proba: 255,
                    bits: vec![],
                    val: 1,
                },
                TestCase {
                    name: String::from("Proba = 0, we almost surely get a 1"),
                    proba: 0,
                    // Interestingly, with proba=0 we still get 4 bits that are 0.
                    bits: vec![0, 1, 2, 66],
                    val: 0,
                },
                TestCase {
                    name: String::from("Proba = 0.1, we get mostly 1s"),
                    proba: 26,
                    bits: vec![0, 1, 2, 3, 4, 6, 10, 21, 34, 58, 83, 87, 92],
                    val: 0,
                },
                TestCase {
                    name: String::from("Proba = 0.8, we get mostly 0s"),
                    proba: 204,
                    bits: vec![49, 50, 51, 61, 63, 70, 78, 80, 86, 88, 89],
                    val: 1,
                },
            ] {
                let mut br = VP8BitReader {
                    value: 0,
                    range: 0,
                    bits: 0,
                    buf: &buf as *const u8,
                    buf_end: unsafe { (&buf as *const u8).add(buf.len()) },
                    buf_max: unsafe { (&buf as *const u8).add(packed) },
                    eof: 0,
                };

                for i in 0..100 {
                    let want = if tc.bits.contains(&i) { tc.val } else { 1 - tc.val };
                    verify_eq!(want, unsafe { get_bit(&mut br, tc.proba, c"test".as_ptr()) })
                        .failure_message("For '{tc.name}' at bit {i}")?;
                }
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_get_signed() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // It doesn't accurately represent the expected usage nor clearly test
        // some particular identified properties.
        let lock = BITTRACE_LOCK.read().unwrap();

        // The hex values are random and do not represent anything particular.
        let buf = [0xa3u8, 0x4f, 0xe1, 0x2b, 0x7c, 0x90, 0x6d, 0x08, 0xf5, 0xc9];
        // Number of bytes that can be read packed by BITS bits.
        let packed = buf.len() - (buf.len() % (BITS >> 3) as usize);

        // List of bits that should flip the sign of `v`.
        let flipping = vec![1, 3, 7, 8, 10, 13, 14, 15, 16, 17, 18, 19];

        #[derive(Default)]
        struct TestCase {
            name: String,
            v: c_int,
            // The flipped value. If not provided, -v will be used.
            flipped: Option<c_int>,
        }

        for tc in [
            TestCase { name: String::from("v=50"), v: 50, ..Default::default() },
            TestCase { name: String::from("v=-42"), v: -42, ..Default::default() },
            TestCase { name: String::from("v=0"), v: 0, ..Default::default() },
            TestCase { name: String::from("v=c_int::MAX"), v: c_int::MAX, ..Default::default() },
            TestCase {
                name: String::from("v=c_int::MIN"),
                v: c_int::MIN,
                // -c_int::MIN doesn't fit in c_int. For some reason, the function returns
                // c_int::MIN in this case.
                flipped: Some(c_int::MIN),
            },
        ] {
            let mut br = VP8BitReader {
                value: 0,
                range: 0,
                bits: 0,
                buf: &buf as *const u8,
                buf_end: unsafe { (&buf as *const u8).add(buf.len()) },
                buf_max: unsafe { (&buf as *const u8).add(packed) },
                eof: 0,
            };

            for i in 0..20 {
                let flipped = tc.flipped.unwrap_or_else(|| -tc.v);
                let want = if flipping.contains(&i) { flipped } else { tc.v };
                verify_eq!(want, vp8_get_signed(&mut br, tc.v, c"test".as_ptr()))
                    .failure_message("For '{tc.name}' at bit {i}")?;
            }
        }

        Ok(())
    }

    #[gtest]
    fn test_bit_trace() -> Result<()> {
        // TODO: b/425837989 - We need to take the RWLock in write mode for the tests to work with
        // bittrace=true.
        // We should consider changing the way logging is done when porting to idiomatic Rust.
        // Typically we could have one logging per VP8BitReader (or VP8Decoder to avoid one output
        // per partition, and reference it in the VP8BitReader).
        // This would also allow to fix the bug where the first read is not counted and cleanup the
        // "if (pos - last_pos).abs() > 32".
        // A nice way to do that without any overhead is to have a conditional field with some
        // tricks like this one:
        // https://stackoverflow.com/questions/76544247/constructor-of-struct-with-fields-dependent-on-feature
        let lock = BITTRACE_LOCK.write().unwrap();
        unsafe { LABELS = LoggedLabels::new() };
        let buf = [
            00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10,
        ];
        // Number of bytes that can be read packed by BITS bits.
        let packed = buf.len() - (buf.len() % (BITS >> 3) as usize);
        let mut br = VP8BitReader {
            value: 0,
            range: 0,
            bits: 0,
            buf: &buf as *const u8,
            buf_end: unsafe { (&buf as *const u8).add(buf.len()) },
            buf_max: unsafe { (&buf as *const u8).add(packed) },
            eof: 0,
        };

        unsafe {
            (*(&raw mut LABELS)).capture_stdout();

            br.buf = br.buf.add(1);
            bit_trace_impl(&mut br, c"test".as_ptr());
            br.buf = br.buf.add(2);
            bit_trace_impl(&mut br, c"test2".as_ptr());

            br.buf = br.buf.add(2);
            bit_trace_impl(&mut br, c"test".as_ptr());
            br.buf = br.buf.add(2);
            bit_trace_impl(&mut br, c"test2".as_ptr());

            br.buf = br.buf.add(1);
            bit_trace_impl(&mut br, c"test3".as_ptr());

            // The first read is missing. This is work as implemented:
            // bit_trace_impl is only initialized when called the first time and therefore
            // doesn't know where the buffer initially started.
            #[cfg(not(feature = "bittrace_bytes"))]
            let want = "=== Bit traces ===
test             :     16 bits   \t[28.57%] [count:       2]
test2            :     32 bits   \t[57.14%] [count:       2]
test3            :      8 bits   \t[14.29%] [count:       1]
Total: 56 bits
";

            // At the time of writing, tests are not ran automatically with bittrace_bytes=true but
            // this allows manual verification.
            #[cfg(feature = "bittrace_bytes")]
            let want = "=== Bit traces ===
test             :      2 bytes   \t[28.57%] [count:       2]
test2            :      4 bytes   \t[57.14%] [count:       2]
test3            :      1 bytes   \t[14.29%] [count:       1]
Total: 7 bytes
";

            // We have to manually call print_bit_traces to ensure the output is written.
            // Obviously we're not testing the `atexit` part ...
            print_bit_traces();
            verify_eq!(
                str::from_utf8((*(&raw const LABELS)).testonly_output.as_ref().unwrap())?,
                want
            )?;
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_get_value() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // It doesn't accurately represent the expected usage nor clearly test
        // some particular identified properties.

        let lock = BITTRACE_LOCK.read().unwrap();
        // The hex values are random and do not represent anything particular.
        let buf = [0xa3u8, 0x4f, 0xe1, 0x2b, 0x7c, 0x90, 0x6d, 0x08, 0xf5, 0xc9];

        // Number of bytes that can be read packed by BITS bits.
        let packed = buf.len() - (buf.len() % (BITS >> 3) as usize);

        #[derive(Default)]
        struct TestCase {
            name: String,
            bits: Vec<c_int>,
            expected: Vec<u32>,
            expected_pos: *const u8,
            expected_bits: c_int,
        }

        for tc in [
            TestCase {
                name: String::from("8 * 8 bits"),
                bits: vec![8, 8, 8, 8, 8, 8, 8, 8],
                expected: vec![0x51, 0xA7, 0xF0, 0x95, 0xBE, 0x48, 0x36, 0x84],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len() - 1) },
                expected_bits: 2,
            },
            TestCase {
                name: String::from("4 * 16 bits"),
                bits: vec![16, 16, 16, 16],
                expected: vec![0x51A7, 0xF095, 0xBE48, 0x3684],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len() - 1) },
                expected_bits: 2,
            },
            TestCase {
                name: String::from("2 * 32 bits"),
                bits: vec![32, 32],
                expected: vec![0x51A7F095, 0xBE483684],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len() - 1) },
                expected_bits: 2,
            },
            TestCase {
                name: String::from("Read past end returns 0"),
                bits: vec![32, 32, 32, 32],
                expected: vec![0x51A7F095, 0xBE483684, 0x7AE48000, 0x0],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len()) },
                expected_bits: -1,
            },
            // In binary, output is:
            // 01010001101001111111000010010101101111100100100000110110100001001111010111001001000
            // So expected values for this test are:
            // 0101000 1 10100111 111100001 00101011011111001
            TestCase {
                name: String::from("Mixed numbers of bits"),
                bits: vec![7, 1, 8, 9, 17],
                expected: vec![0x28, 0x1, 0xA7, 0x1E1, 0x56F9],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len() - 3) },
                expected_bits: 8,
            },
        ] {
            let mut br = VP8BitReader {
                value: 0,
                range: 0,
                bits: 0,
                buf: &buf as *const u8,
                buf_end: unsafe { (&buf as *const u8).add(buf.len()) },
                buf_max: unsafe { (&buf as *const u8).add(packed) },
                eof: 0,
            };

            for (i, (bits, want)) in tc.bits.iter().zip(tc.expected.iter()).enumerate() {
                let got = vp8_get_value(&mut br, *bits, c"test".as_ptr());
                verify_eq!(*want, got).failure_message("For '{tc.name}' at bit {i}")?;
            }

            // Verify that the position reached in the buffer is the expected one.
            verify_eq!(tc.expected_pos, br.buf).failure_message("For '{tc.name}'")?;
            verify_eq!(tc.expected_bits, br.bits).failure_message("For '{tc.name}'")?;
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_get_signed_value() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // It doesn't accurately represent the expected usage nor clearly test
        // some particular identified properties.

        let lock = BITTRACE_LOCK.read().unwrap();
        // The hex values are random and do not represent anything particular.
        let buf = [0xa3u8, 0x4f, 0xe1, 0x2b, 0x7c, 0x90, 0x6d, 0x08, 0xf5, 0xc9];

        // Number of bytes that can be read packed by BITS bits.
        let packed = buf.len() - (buf.len() % (BITS >> 3) as usize);

        #[derive(Default)]
        struct TestCase {
            name: String,
            bits: Vec<c_int>,
            expected: Vec<i32>,
            expected_pos: *const u8,
            expected_bits: c_int,
        }

        // Compared to tests for vp8_get_value, each calls reads one more bit after
        // reading the value, which gives the sign.
        // So the first value read is always either the same or the opposite of
        // the one in previous test, but after that, the values change.
        // The number of bits read increase by the number of values read.
        for tc in [
            TestCase {
                name: String::from("8 * 8 bits"),
                bits: vec![8, 8, 8, 8, 8, 8, 8, 8],
                expected: vec![-0x51, -0x4F, 0xC2, -0xAD, -0xE4, -0x6, 0xA1, 0x3D],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len()) },
                expected_bits: 2,
            },
            TestCase {
                name: String::from("4 * 16 bits"),
                bits: vec![16, 16, 16, 16],
                expected: vec![-0x51A7, 0xE12B, -0xF920, -0xB423],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len()) },
                expected_bits: 6,
            },
            TestCase {
                name: String::from("2 * 32 bits"),
                bits: vec![32, 32],
                expected: vec![-0x51A7F095, -0x7C906D08],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len() - 1) },
                expected_bits: 0,
            },
            TestCase {
                name: String::from("Read past end returns 0"),
                bits: vec![32, 32, 32, 32],
                expected: vec![-0x51A7F095, -0x7C906D08, -0x146E0000, 0x0],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len()) },
                expected_bits: -1,
            },
            // In binary, output is:
            // 01010001101001111111000010010101101111100100100000110110100001001111010111001001000
            // So expected values for this test are:
            // -0101000 1 -01001111 -110000100 01011011111001001
            TestCase {
                name: String::from("Mixed numbers of bits"),
                bits: vec![7, 1, 8, 9, 17],
                expected: vec![-0x28, 0x1, -0x9F, 0x109, 0x16F92],
                expected_pos: unsafe { (&buf as *const u8).add(buf.len() - 3) },
                expected_bits: 3,
            },
        ] {
            let mut br = VP8BitReader {
                value: 0,
                range: 0,
                bits: 0,
                buf: &buf as *const u8,
                buf_end: unsafe { (&buf as *const u8).add(buf.len()) },
                buf_max: unsafe { (&buf as *const u8).add(packed) },
                eof: 0,
            };

            for (i, (bits, want)) in tc.bits.iter().zip(tc.expected.iter()).enumerate() {
                let got = unsafe { vp8_get_signed_value(&mut br, *bits, c"test".as_ptr()) };
                verify_eq!(*want, got).failure_message("For '{tc.name}' at bit {i}")?;
            }

            // Verify that the position reached in the buffer is the expected one.
            verify_eq!(tc.expected_pos, br.buf).failure_message("For '{tc.name}'")?;
            verify_eq!(tc.expected_bits, br.bits).failure_message("For '{tc.name}'")?;
        }

        Ok(())
    }

    #[gtest]
    fn test_vp8_ldo_fill_bit_window() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // It doesn't accurately represent the expected usage nor clearly test
        // some particular identified properties.

        let lock = BITTRACE_LOCK.read().unwrap();

        // The hex values are random and do not represent anything particular.
        let buf = [0xa3u8, 0x4f, 0xe1, 0x2b, 0x7c, 0x90, 0x6d, 0x08, 0xf5, 0xc9];
        let mut br = VP8LBitReader { val: 0, buf: &buf[0], len: 10, pos: 0, bit_pos: 0, eos: 0 };

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 32;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 3161895974889062400)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 4)?;
        verify_eq!(br.bit_pos, 0)?;
        verify_eq!(br.eos, 0)?;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 32;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 607300387751415715)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 8)?;
        verify_eq!(br.bit_pos, 0)?;
        verify_eq!(br.eos, 0)?;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 32;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 16)?;
        verify_eq!(br.eos, 0)?;

        // Reached the end, the result won't change.
        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 32;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 32)?;
        verify_eq!(br.eos, 0)?;

        // Reset for a new test with bit_pos = 48
        br.pos = 0;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 48;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 3161895978277341293)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 4)?;
        verify_eq!(br.bit_pos, 16)?;
        verify_eq!(br.eos, 0)?;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 48;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 0)?;
        verify_eq!(br.eos, 0)?;

        // Reached the end, the result won't change.
        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 48;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 48)?;
        verify_eq!(br.eos, 0)?;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 48;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 48)?;
        verify_eq!(br.eos, 0)?;

        // Reset for a new test with bit_pos = 64
        br.pos = 0;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 64;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 3161895978277341293)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 4)?;
        verify_eq!(br.bit_pos, 32)?;
        verify_eq!(br.eos, 0)?;

        // bit_pos is already >= 32, so let's not modify it.
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 607300387751415715)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 8)?;
        verify_eq!(br.bit_pos, 0)?;
        verify_eq!(br.eos, 0)?;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 64;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 48)?;
        verify_eq!(br.eos, 0)?;

        // vp8l_do_fill_bit_window cannot be called if bit_pos < VP8L_WBITS == 32
        br.bit_pos = 64;
        vp8l_do_fill_bit_window(&mut br);
        verify_eq!(br.val, 14552547037586140129)?;
        verify_eq!(br.buf, buf.as_ptr())?;
        verify_eq!(br.pos, 10)?;
        verify_eq!(br.bit_pos, 64)?;
        verify_eq!(br.eos, 0)?;

        Ok(())
    }
}
