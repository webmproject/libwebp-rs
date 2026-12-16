// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! main entry for the decoder

use crate::dec::{
    vp8_enter_critical, vp8_exit_critical, vp8_init_frame, vp8_parse_intra_mode_row,
    vp8_parse_proba, vp8_parse_quant, vp8_process_row, vp8_reset_proba,
    webp_deallocate_alpha_memory, QuantT, VP8BandProbas, VP8Decoder, VP8FilterHeader,
    VP8FrameHeader, VP8Io, VP8PictureHeader, VP8ProbaArray, VP8SegmentHeader, B_DC_PRED,
    DEC_MAJ_VERSION, DEC_MIN_VERSION, DEC_REV_VERSION, MAX_NUM_PARTITIONS, MB_FEATURE_TREE_PROBS,
    NUM_MB_SEGMENTS, VP8MB, VP8MBData, VP8QuantMatrix,
};
use crate::dsp::{get_vp8_cpu_info, vp8_dec_dsp, CPUFeature, VP8WHT};
use crate::utils::{
    vp8_get, vp8_get_bit, vp8_get_bit_alt, vp8_get_signed, vp8_get_signed_value, vp8_get_value,
    vp8_init_bit_reader, VP8BitReader, VP8LocalBitReader, VP8LocalBitVal, WebPGetWorkerInterface,
};
use crate::utils::{webp_safe_calloc, webp_safe_free};
use crate::webp::decode::{VP8StatusCode, WEBP_DECODER_ABI_VERSION};
use crate::webp::format_constants::VP8_FRAME_HEADER_SIZE;
use crate::webp::types::webp_abi_is_incompatible;
use crate::webp_dsp_init_func;
use libc::{c_char, c_int, c_void, memset, size_t};
use std::ffi::CStr;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

//------------------------------------------------------------------------------

/// Return the decoder's version number, packed in hexadecimal using 8bits for
/// each of major/minor/revision. E.g: v2.5.7 is 0x020507.
#[unsafe(export_name = prefix!(WebPGetDecoderVersion))]
pub extern "C" fn WebPGetDecoderVersion() -> c_int {
    (DEC_MAJ_VERSION as c_int) << 16 | (DEC_MIN_VERSION as c_int) << 8 | DEC_REV_VERSION as c_int
}

//------------------------------------------------------------------------------
// Signature and atomic dispatch for get_coeffs() variants below.

type GetCoeffsFunc = unsafe fn(
    br: &mut VP8BitReader,
    prob: &[&VP8BandProbas; 17],
    ctx: usize,
    dq: &QuantT,
    n: usize,
    out: &mut [i16; 16],
) -> c_int;

static USE_GET_COEFFS_ALT: AtomicBool = AtomicBool::new(false);

webp_dsp_init_func!(init_get_coeffs, {
    let use_alt =
        get_vp8_cpu_info().is_some_and(|get_cpu_info| get_cpu_info(CPUFeature::SlowSSSE3) != 0);
    USE_GET_COEFFS_ALT.store(use_alt, Ordering::Relaxed);
});

fn select_get_coeffs() -> GetCoeffsFunc {
    if USE_GET_COEFFS_ALT.load(Ordering::Relaxed) {
        get_coeffs::<true>
    } else {
        get_coeffs::<false>
    }
}

//------------------------------------------------------------------------------
// VP8Decoder

const VP8_SIGNATURE_BYTES: [u8; 3] = [0x9d, 0x01, 0x2a];
const GLOBAL_HEADER_LABEL: *const c_char = c"global-header".as_ptr();
const COEFFS_LABEL: *const c_char = c"coeffs".as_ptr();

#[inline(always)]
fn read_le_u24(bytes: [u8; 3]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

fn set_ok(dec: &mut VP8Decoder) {
    dec.status = VP8StatusCode::Vp8StatusOk;
    dec.error_msg = c"OK".as_ptr();
}

/// Internal, version-checked, entry point
#[must_use]
#[unsafe(export_name = prefix!(VP8InitIoInternal))]
pub unsafe extern "C" fn vp8_init_io_internal(io: *mut VP8Io, version: c_int) -> c_int {
    if (webp_abi_is_incompatible(version, WEBP_DECODER_ABI_VERSION)) {
        return 0; // mismatch error
    }
    if !io.is_null() {
        // SAFETY: `io` was checked non-null above; caller guarantees it is valid for writes and
        // properly aligned for `VP8Io`.
        unsafe {
            ptr::write(io, VP8Io::default());
        }
    }
    1
}

/// Create a new decoder object.
///
/// # Safety
///
/// The active global `WebPWorkerInterface` returned by `WebPGetWorkerInterface()` must point to an
/// initialized table whose `init` hook is safe to call on a zero-initialized `WebPWorker` without
/// data races during this call.
// SAFETY: `prefix!(VP8New)` yields the crate's globally unique symbol matching `VP8New()` in
// `src/dec/vp8_dec.h`.
#[must_use]
#[unsafe(export_name = prefix!(VP8New))]
pub unsafe extern "C" fn vp8_new() -> *mut VP8Decoder {
    let dec = webp_safe_calloc(1, size_of::<VP8Decoder>()).cast::<VP8Decoder>();
    if dec.is_null() {
        return ptr::null_mut();
    }
    const { assert!(align_of::<VP8Decoder>() <= align_of::<u64>()) };
    {
        // SAFETY: `dec` is non-null (checked above). By `webp_safe_calloc`'s safety-usable
        // invariant, it points to an exclusively owned, live, zero-initialized, writable
        // allocation of `size_of::<VP8Decoder>()` bytes (with `size_of::<VP8Decoder>() <=
        // isize::MAX`) aligned to at least `align_of::<u64>() >= align_of::<VP8Decoder>()`
        // (checked by the `const` assertion above). All-zero bytes are valid for every field of
        // `VP8Decoder` (`Vp8StatusOk == 0`, `WebPWorkerStatus::NotOk == 0`, `false`, zero
        // integers, null pointers, and `None` hooks).
        let dec_ref = unsafe { &mut *dec };
        set_ok(dec_ref);
        dec_ref.ready = false;
        dec_ref.num_parts_minus_one = 0;
    }
    // SAFETY: Caller guarantees `WebPGetWorkerInterface()` returns a non-null, aligned, readable
    // `WebPWorkerInterface` pointer with no concurrent mutation.
    let init = unsafe { (&raw const (*WebPGetWorkerInterface()).init).read() }
        .expect("init hook is not set");
    // SAFETY: `dec` points to the live, aligned, exclusively owned `VP8Decoder`; `dec_ref` has
    // ended, so projecting with `&raw mut` preserves `dec`'s raw provenance.
    let worker = unsafe { &raw mut (*dec).worker };
    // SAFETY: `worker` is non-null, aligned, exclusively owned, and zero-initialized.
    unsafe { init(worker) };
    init_get_coeffs();
    dec
}

/// Return current status of the decoder.
///
/// # Safety
///
/// If `dec` is non-null, it must be aligned and `(*dec).status` must lie within a live allocation,
/// be initialized to a valid `VP8StatusCode`, and undergo no concurrent writes during this call.
// SAFETY: `prefix!(VP8Status)` yields the crate's globally unique symbol matching `VP8Status()`
// in `src/dec/vp8_dec.h`.
#[unsafe(export_name = prefix!(VP8Status))]
pub unsafe extern "C" fn vp8_status(dec: *mut VP8Decoder) -> VP8StatusCode {
    if dec.is_null() {
        VP8StatusCode::Vp8StatusInvalidParam
    } else {
        // SAFETY: `dec` is non-null (checked above), and `# Safety` guarantees `(*dec).status` is
        // aligned, live, initialized, and not concurrently written.
        unsafe { (&raw const (*dec).status).read() }
    }
}

/// Return a readable string corresponding to the last status.
///
/// # Safety
///
/// If `dec` is non-null, it must be aligned and `(*dec).error_msg` must lie within a live
/// allocation, be initialized, and undergo no concurrent writes during this call.
// SAFETY: `prefix!(VP8StatusMessage)` yields the crate's globally unique symbol matching
// `VP8StatusMessage()` in `src/dec/vp8_dec.h`.
#[unsafe(export_name = prefix!(VP8StatusMessage))]
pub unsafe extern "C" fn vp8_status_message(dec: *mut VP8Decoder) -> *const c_char {
    if dec.is_null() {
        return c"no object".as_ptr();
    }
    // SAFETY: `dec` is non-null (checked above), and `# Safety` guarantees `(*dec).error_msg` is
    // aligned, live, initialized, and not concurrently written.
    let msg = unsafe { (&raw const (*dec).error_msg).read() };
    if msg.is_null() {
        c"OK".as_ptr()
    } else {
        msg
    }
}

/// Destroy the decoder object.
///
/// # Safety
///
/// If `dec` is non-null, it must have been returned by `vp8_new()`, must not have been freed yet,
/// must satisfy `vp8_clear`'s preconditions, and ownership is exclusively transferred to this call
/// with no further accesses afterward.
// SAFETY: `prefix!(VP8Delete)` yields the crate's globally unique symbol matching `VP8Delete()`
// in `src/dec/vp8_dec.h`.
#[unsafe(export_name = prefix!(VP8Delete))]
pub unsafe extern "C" fn vp8_delete(dec: *mut VP8Decoder) {
    if !dec.is_null() {
        // SAFETY: `dec` is non-null (checked above) and satisfies `vp8_clear`'s preconditions per
        // `# Safety`.
        unsafe { vp8_clear(dec) };
        webp_safe_free(dec.cast::<c_void>());
    }
}

/// Records the first error reported on `dec` using raw field accesses (without forming `&mut`
/// references into `*dec`). Always returns `0`.
///
/// # Safety
///
/// If `dec` is non-null, the caller must ensure it is aligned within a live allocation where
/// `(*dec).incremental` and `(*dec).status` are initialized and readable with no concurrent writes
/// during this call, and when `(*dec).status == VP8StatusCode::Vp8StatusOk`, that `(*dec).status`,
/// `(*dec).error_msg`, and `(*dec).ready` are valid for writes with no concurrent reads or writes
/// during this call.
// TODO(b/588304727): `idec_dec::decode_remaining` currently passes `&*dec` to `save_context` on
// the main thread while a worker thread may call `vp8_set_error`. Remove that whole-struct `&*dec`
// borrow in `idec_dec.rs` so multi-threaded incremental decoding satisfies this contract.
pub unsafe fn vp8_set_error(
    dec: *mut VP8Decoder,
    error: VP8StatusCode,
    msg: *const c_char,
) -> c_int {
    if dec.is_null() {
        return 0;
    }
    // SAFETY: `dec` is non-null (checked above), and `# Safety` guarantees `(*dec).incremental` is
    // aligned, live, initialized, and readable with no concurrent writes.
    let incremental = unsafe { (&raw const (*dec).incremental).read() };
    // VP8_STATUS_SUSPENDED is only meaningful in incremental decoding.
    debug_assert!(incremental || error != VP8StatusCode::Vp8StatusSuspended);
    // SAFETY: `dec` is non-null, and `# Safety` guarantees `(*dec).status` is aligned, live,
    // initialized, and readable with no concurrent writes.
    let status = unsafe { (&raw const (*dec).status).read() };
    // The oldest error reported takes precedence over the new one.
    if status == VP8StatusCode::Vp8StatusOk {
        // SAFETY: `(*dec).status` is aligned, live, and valid for writes with no concurrent reads
        // or writes during this call per `# Safety` (`status == Vp8StatusOk` checked above).
        unsafe { (&raw mut (*dec).status).write(error) };
        // SAFETY: `(*dec).error_msg` is aligned, live, and valid for writes with no concurrent
        // reads or writes during this call per `# Safety`.
        unsafe { (&raw mut (*dec).error_msg).write(msg) };
        // SAFETY: `(*dec).ready` is aligned, live, and valid for writes with no concurrent reads
        // or writes during this call per `# Safety`.
        unsafe { (&raw mut (*dec).ready).write(false) };
    }
    0
}

//------------------------------------------------------------------------------
// Miscellaneous VP8/VP8L bitstream probing functions.

fn check_signature(data: &[u8]) -> bool {
    data.starts_with(&VP8_SIGNATURE_BYTES)
}

fn get_info(header: &[u8; VP8_FRAME_HEADER_SIZE], chunk_size: size_t) -> Option<(c_int, c_int)> {
    if !check_signature(&header[3..]) {
        return None; // Wrong signature.
    }
    let bits = read_le_u24([header[0], header[1], header[2]]);
    let key_frame = (bits & 1) == 0;
    let profile = (bits >> 1) & 7;
    let show = (bits >> 4) & 1;
    let partition_length = (bits >> 5) as usize;
    let w = c_int::from(u16::from_le_bytes([header[6], header[7]]) & 0x3fff);
    let h = c_int::from(u16::from_le_bytes([header[8], header[9]]) & 0x3fff);
    if !key_frame || profile > 3 || show == 0 || partition_length >= chunk_size || w == 0 || h == 0
    {
        return None;
    }
    Some((w, h))
}

/// Returns `1` if the first 3 bytes in `data` contain the VP8 signature, `0` otherwise.
///
/// # Safety
///
/// If `data` is non-null and `data_size >= 3`, `data` must be valid for reads of 3 initialized
/// bytes within a single live allocation with no concurrent mutation during this call.
#[must_use]
pub unsafe fn vp8_check_signature(data: *const u8, data_size: size_t) -> c_int {
    if data.is_null() || data_size < VP8_SIGNATURE_BYTES.len() {
        return 0;
    }
    // SAFETY: `data` is non-null, `u8` has alignment 1, `data_size >= 3` was checked above, and
    // `# Safety` guarantees 3 live, initialized, unmutated bytes at `data`.
    let prefix = unsafe { slice::from_raw_parts(data, VP8_SIGNATURE_BYTES.len()) };
    c_int::from(check_signature(prefix))
}

/// Validates the VP8 data header and retrieves basic width and height. Returns `0` on formatting
/// error. `width` and `height` may be null.
///
/// # Safety
///
/// - If `data` is non-null and `data_size >= VP8_FRAME_HEADER_SIZE`, `data` must be valid for
///   reads of `VP8_FRAME_HEADER_SIZE` initialized bytes within a single live allocation with no
///   concurrent mutation during this call.
/// - If `width` (resp. `height`) is non-null and the header is valid, it must be aligned, valid
///   for writes of `c_int`, and disjoint from `data[..VP8_FRAME_HEADER_SIZE]` with no concurrent
///   access during this call.
#[must_use]
pub unsafe fn vp8_get_info(
    data: *const u8,
    data_size: size_t,
    chunk_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    if data.is_null() || data_size < VP8_FRAME_HEADER_SIZE {
        return 0; // not enough data
    }
    // SAFETY: `data` is non-null, `u8` has alignment 1, `data_size >= VP8_FRAME_HEADER_SIZE` was
    // checked above, and `# Safety` guarantees `VP8_FRAME_HEADER_SIZE` live, initialized bytes.
    let header_slice = unsafe { slice::from_raw_parts(data, VP8_FRAME_HEADER_SIZE) };
    let Ok(header) = <&[u8; VP8_FRAME_HEADER_SIZE]>::try_from(header_slice) else {
        return 0;
    };
    let Some((w, h)) = get_info(header, chunk_size) else {
        return 0;
    };
    if !width.is_null() {
        // SAFETY: `width` is non-null (checked above), header parsing succeeded, and `# Safety`
        // guarantees `width` is aligned and valid for an uncontended write of `c_int`.
        unsafe { width.write(w) };
    }
    if !height.is_null() {
        // SAFETY: `height` is non-null (checked above), header parsing succeeded, and `# Safety`
        // guarantees `height` is aligned and valid for an uncontended write of `c_int`.
        unsafe { height.write(h) };
    }
    1
}

//------------------------------------------------------------------------------
// Header parsing

fn reset_segment_header(hdr: &mut VP8SegmentHeader) {
    hdr.use_segment = false;
    hdr.update_map = false;
    hdr.absolute_delta = true;
    hdr.quantizer = [0; NUM_MB_SEGMENTS as usize];
    hdr.filter_strength = [0; NUM_MB_SEGMENTS as usize];
}

/// # Safety
///
/// `br` must hold valid internal bit-reader state (as initialized by `vp8_init_bit_reader`) whose
/// buffer pointers (`buf`, `buf_end`, `buf_max`) refer to a live, readable, unmutated byte buffer
/// for the duration of the call.
#[inline(always)]
unsafe fn read_header_bit(br: &mut VP8BitReader) -> bool {
    // Note: `vp8_get` is declared safe despite dereferencing `br`'s raw buffer pointers; `# Safety`
    // supplies that precondition and `GLOBAL_HEADER_LABEL` is a `'static` NUL-terminated literal.
    vp8_get(br, GLOBAL_HEADER_LABEL) != 0
}

/// # Safety
///
/// Same `br` buffer-validity precondition as `read_header_bit`.
#[inline(always)]
unsafe fn read_header_value(br: &mut VP8BitReader, bits: c_int) -> u32 {
    // Note: `vp8_get_value` is declared safe despite dereferencing `br`'s raw buffer pointers;
    // `# Safety` supplies that precondition and `GLOBAL_HEADER_LABEL` is a `'static` literal.
    vp8_get_value(br, bits, GLOBAL_HEADER_LABEL)
}

/// # Safety
///
/// Same `br` buffer-validity precondition as `read_header_bit`.
#[inline(always)]
unsafe fn read_header_signed(br: &mut VP8BitReader, bits: c_int) -> i32 {
    // SAFETY: Caller upholds `br`'s internal buffer validity and `GLOBAL_HEADER_LABEL` is a
    // `'static` NUL-terminated C string literal.
    unsafe { vp8_get_signed_value(br, bits, GLOBAL_HEADER_LABEL) }
}

/// Paragraph 9.3
///
/// # Safety
///
/// `br` must satisfy `read_header_bit`'s precondition, and its backing buffer must be disjoint
/// from `hdr` and `segments`.
#[must_use]
unsafe fn parse_segment_header(
    br: &mut VP8BitReader,
    hdr: &mut VP8SegmentHeader,
    segments: &mut [u8; MB_FEATURE_TREE_PROBS],
) -> bool {
    // SAFETY: `br` satisfies `read_header_bit`'s contract per `# Safety`.
    hdr.use_segment = unsafe { read_header_bit(br) };
    if !hdr.use_segment {
        hdr.update_map = false;
        return br.eof == 0;
    }
    // SAFETY: `br` remains valid across sequential header bit reads.
    hdr.update_map = unsafe { read_header_bit(br) };
    // SAFETY: `br` remains valid across sequential header bit reads.
    if unsafe { read_header_bit(br) } {
        // update data
        // SAFETY: `br` remains valid across sequential header bit reads.
        hdr.absolute_delta = unsafe { read_header_bit(br) };
        for quant in &mut hdr.quantizer {
            // SAFETY: `br` remains valid across sequential header bit reads.
            *quant = if unsafe { read_header_bit(br) } {
                // SAFETY: `br` remains valid across sequential header bit reads.
                (unsafe { read_header_signed(br, 7) }) as i8
            } else {
                0
            };
        }
        for strength in &mut hdr.filter_strength {
            // SAFETY: `br` remains valid across sequential header bit reads.
            *strength = if unsafe { read_header_bit(br) } {
                // SAFETY: `br` remains valid across sequential header bit reads.
                (unsafe { read_header_signed(br, 6) }) as i8
            } else {
                0
            };
        }
    }
    if hdr.update_map {
        for seg in segments {
            // SAFETY: `br` remains valid across sequential header bit reads.
            *seg = if unsafe { read_header_bit(br) } {
                // SAFETY: `br` remains valid across sequential header bit reads.
                (unsafe { read_header_value(br, 8) }) as u8
            } else {
                255
            };
        }
    }
    br.eof == 0
}

/// Paragraph 9.5
/// If we don't have all the necessary data in `buf`, this function returns `Vp8StatusSuspended` in
/// incremental decoding and `Vp8StatusNotEnoughData` otherwise. No bitreader is ever initialized
/// past the end of `buf`. If even the partition sizes are missing, returns
/// `Vp8StatusNotEnoughData` as an unrecoverable error.
///
/// # Safety
///
/// The caller must ensure:
/// - `br` satisfies `read_header_bit`'s precondition and its backing buffer is disjoint from
///   `num_parts_minus_one` and `parts`.
/// - `buf_ptr` is non-null, has the same address as `buf.as_ptr()`, and is derived from a single
///   live allocation valid for pointer offsets in `0..=buf.len()` and reads of `buf.len()`
///   initialized bytes (retaining the caller's raw provenance rather than `buf`'s narrowed slice
///   provenance, so incremental remapping can extend the final partition within that allocation).
/// - Callers reading the initialized entries of `parts` after this call returns must keep
///   `buf_ptr`'s underlying allocation live and unmutated over every byte read until those bit
///   readers are cleared, reinitialized, or remapped.
unsafe fn parse_partitions(
    br: &mut VP8BitReader,
    num_parts_minus_one: &mut u32,
    parts: &mut [VP8BitReader; MAX_NUM_PARTITIONS],
    incremental: bool,
    buf_ptr: *const u8,
    buf: &[u8],
) -> VP8StatusCode {
    // SAFETY: `br` satisfies `read_header_value`'s contract per `# Safety`.
    let last_part = (1usize << unsafe { read_header_value(br, 2) }) - 1;
    *num_parts_minus_one = last_part as u32;
    let Some((sizes, mut rest)) = buf.split_at_checked(3 * last_part) else {
        // We can't even read the partition sizes. That's a failure.
        return VP8StatusCode::Vp8StatusNotEnoughData;
    };
    let mut offset = sizes.len();
    for (part, size_bytes) in parts[..last_part].iter_mut().zip(sizes.chunks_exact(3)) {
        let psize =
            (read_le_u24([size_bytes[0], size_bytes[1], size_bytes[2]]) as usize).min(rest.len());
        let (part_data, tail) = rest.split_at(psize);
        // SAFETY: Invariant `offset + rest.len() == buf.len()` keeps `offset <= buf.len() <=
        // isize::MAX` within `buf_ptr`'s live allocation (including one-past-the-end when empty)
        // while preserving `buf_ptr`'s full raw provenance.
        let part_ptr = unsafe { buf_ptr.add(offset) };
        // SAFETY: `part` is an exclusive `&mut VP8BitReader`, and `part_ptr` shares the address of
        // `part_data.as_ptr()` (non-null, readable for `part_data.len()` initialized bytes of
        // `buf`). The post-call lifetime obligation is propagated via `# Safety`.
        if unsafe { vp8_init_bit_reader(part, part_ptr, part_data.len()) } == 0 {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        offset += part_data.len();
        rest = tail;
    }
    // SAFETY: Invariant `offset + rest.len() == buf.len()` keeps `offset <= buf.len() <=
    // isize::MAX` within `buf_ptr`'s live allocation while preserving `buf_ptr`'s full raw
    // provenance for incremental remapping.
    let last_ptr = unsafe { buf_ptr.add(offset) };
    // SAFETY: `&mut parts[last_part]` is exclusive (`last_part < 8 == MAX_NUM_PARTITIONS`), and
    // `last_ptr` shares the address of `rest.as_ptr()` (non-null, readable for `rest.len()`
    // initialized bytes). The post-call lifetime obligation is propagated via `# Safety`.
    if unsafe { vp8_init_bit_reader(&mut parts[last_part], last_ptr, rest.len()) } == 0 {
        return VP8StatusCode::Vp8StatusBitstreamError;
    }
    if !rest.is_empty() {
        return VP8StatusCode::Vp8StatusOk;
    }
    if incremental {
        // Init is ok, but there's not enough data.
        VP8StatusCode::Vp8StatusSuspended
    } else {
        VP8StatusCode::Vp8StatusNotEnoughData
    }
}

/// Paragraph 9.4
///
/// # Safety
///
/// `br` must satisfy `read_header_bit`'s precondition, and its backing buffer must be disjoint
/// from `hdr` and `filter_type`.
#[must_use]
unsafe fn parse_filter_header(
    br: &mut VP8BitReader,
    hdr: &mut VP8FilterHeader,
    filter_type: &mut c_int,
) -> bool {
    // SAFETY: `br` satisfies `read_header_bit`'s contract per `# Safety`.
    hdr.simple = unsafe { read_header_bit(br) };
    // SAFETY: `br` remains valid across sequential header bit reads.
    hdr.level = unsafe { read_header_value(br, 6) } as c_int;
    // SAFETY: `br` remains valid across sequential header bit reads.
    hdr.sharpness = unsafe { read_header_value(br, 3) } as c_int;
    // SAFETY: `br` remains valid across sequential header bit reads.
    hdr.use_lf_delta = unsafe { read_header_bit(br) };
    // SAFETY: `br` remains valid across sequential header bit reads.
    if hdr.use_lf_delta && unsafe { read_header_bit(br) } {
        for delta in &mut hdr.ref_lf_delta {
            // SAFETY: `br` remains valid across sequential header bit reads.
            if unsafe { read_header_bit(br) } {
                // SAFETY: `br` remains valid across sequential header bit reads.
                *delta = unsafe { read_header_signed(br, 6) };
            }
        }
        for delta in &mut hdr.mode_lf_delta {
            // SAFETY: `br` remains valid across sequential header bit reads.
            if unsafe { read_header_bit(br) } {
                // SAFETY: `br` remains valid across sequential header bit reads.
                *delta = unsafe { read_header_signed(br, 6) };
            }
        }
    }
    *filter_type = if hdr.level == 0 {
        0
    } else if hdr.simple {
        1
    } else {
        2
    };
    br.eof == 0
}

fn decode_frame_header(tag: [u8; 3]) -> VP8FrameHeader {
    let bits = read_le_u24(tag);
    VP8FrameHeader {
        key_frame: u8::from((bits & 1) == 0),
        profile: ((bits >> 1) & 7) as u8,
        show: ((bits >> 4) & 1) as u8,
        partition_length: bits >> 5,
    }
}

fn apply_keyframe_header(
    raw: &[u8; 7],
    pic_hdr: &mut VP8PictureHeader,
    mb_w: &mut c_int,
    mb_h: &mut c_int,
    io: &mut VP8Io,
) -> Result<(), (VP8StatusCode, &'static CStr)> {
    if !check_signature(raw) {
        return Err((VP8StatusCode::Vp8StatusBitstreamError, c"Bad code word"));
    }
    pic_hdr.width = u16::from_le_bytes([raw[3], raw[4]]) & 0x3fff;
    pic_hdr.xscale = raw[4] >> 6; // ratio: 1, 5/4, 5/3, or 2
    pic_hdr.height = u16::from_le_bytes([raw[5], raw[6]]) & 0x3fff;
    pic_hdr.yscale = raw[6] >> 6;

    let width = c_int::from(pic_hdr.width);
    let height = c_int::from(pic_hdr.height);
    *mb_w = (width + 15) >> 4;
    *mb_h = (height + 15) >> 4;

    // Setup default output area (can be later modified during io.setup()).
    io.width = width;
    io.height = height;
    // IMPORTANT! Use sane dimensions in crop* and scaled* fields so they can be used
    // interchangeably without always testing for 'use_cropping'.
    io.use_cropping = 0;
    io.crop_top = 0;
    io.crop_left = 0;
    io.crop_right = width;
    io.crop_bottom = height;
    io.use_scaling = 0;
    io.scaled_width = width;
    io.scaled_height = height;
    io.mb_w = width; // for soundness
    io.mb_h = height; // ditto
    Ok(())
}

/// # Safety
///
/// The caller must ensure that `dec` is non-null, aligned, and points to a live, initialized
/// `VP8Decoder` with exclusive access to its header, bit-reader, quantizer, probability, and
/// `ready` fields (and readable, unmutated `incremental`), with no references into `*dec`
/// currently live, and that `dec` is disjoint from `io` and `data`. `data_ptr` must be non-null,
/// share the address of `data.as_ptr()`, and derive from a single live allocation valid for
/// pointer offsets in `0..=data.len()` and reads of `data.len()` initialized bytes (retaining the
/// caller's raw provenance rather than `data`'s narrowed slice provenance). Callers that
/// subsequently read `(*dec).br` or `(*dec).parts` after this call returns must keep `data_ptr`'s
/// backing allocation live and unmutated over every byte read until those bit readers are cleared,
/// reinitialized, or remapped.
unsafe fn parse_headers(
    dec: *mut VP8Decoder,
    io: &mut VP8Io,
    data_ptr: *const u8,
    data: &[u8],
) -> Result<(), (VP8StatusCode, &'static CStr)> {
    let Some((&tag, mut rest)) = data.split_first_chunk::<3>() else {
        return Err((VP8StatusCode::Vp8StatusNotEnoughData, c"Truncated header."));
    };
    let mut offset = 3usize;
    if rest.is_empty() {
        return Err((VP8StatusCode::Vp8StatusNotEnoughData, c"Truncated header."));
    }

    // Paragraph 9.1
    let frm_hdr = decode_frame_header(tag);
    let is_key_frame = frm_hdr.key_frame != 0;
    let profile = frm_hdr.profile;
    let show = frm_hdr.show;
    let partition_length = frm_hdr.partition_length as usize;
    // SAFETY: `dec` is non-null, aligned, and `(*dec).frm_hdr` is writable and exclusively
    // accessible per `# Safety`.
    unsafe { (&raw mut (*dec).frm_hdr).write(frm_hdr) };
    if profile > 3 {
        return Err((VP8StatusCode::Vp8StatusBitstreamError, c"Incorrect keyframe parameters."));
    }
    if show == 0 {
        return Err((VP8StatusCode::Vp8StatusUnsupportedFeature, c"Frame not displayable."));
    }

    if is_key_frame {
        // Paragraph 9.2
        let Some((pic_bytes, tail)) = rest.split_first_chunk::<7>() else {
            return Err((VP8StatusCode::Vp8StatusNotEnoughData, c"cannot parse picture header"));
        };
        // SAFETY: `pic_hdr`, `mb_w`, and `mb_h` are disjoint initialized fields of `*dec`,
        // exclusively accessible per `# Safety`.
        let pic_hdr = unsafe { &mut *(&raw mut (*dec).pic_hdr) };
        // SAFETY: Disjoint from `pic_hdr` and `mb_h`; exclusively accessible per `# Safety`.
        let mb_w = unsafe { &mut *(&raw mut (*dec).mb_w) };
        // SAFETY: Disjoint from `pic_hdr` and `mb_w`; exclusively accessible per `# Safety`.
        let mb_h = unsafe { &mut *(&raw mut (*dec).mb_h) };
        apply_keyframe_header(pic_bytes, pic_hdr, mb_w, mb_h, io)?;
        rest = tail;
        offset += 7;

        // SAFETY: Prior disjoint borrows have ended; `(*dec).proba` is initialized and exclusively
        // accessible for this call per `# Safety`.
        vp8_reset_proba(unsafe { &mut *(&raw mut (*dec).proba) });
        // SAFETY: Prior `proba` borrow has ended; `(*dec).segment_hdr` is initialized and
        // exclusively accessible per `# Safety`.
        reset_segment_header(unsafe { &mut *(&raw mut (*dec).segment_hdr) });
    }

    // Check that partition #0 is complete and bind dec.br to this partition only.
    let Some((part0, part_rest)) = rest.split_at_checked(partition_length) else {
        return Err((VP8StatusCode::Vp8StatusNotEnoughData, c"bad partition length"));
    };
    let part0_offset = offset;
    let part_rest_offset = offset + part0.len();

    // Scope all disjoint field borrows strictly before whole-decoder helper calls below.
    {
        // SAFETY: No other reference into `*dec` is live; `(*dec).br` is initialized and
        // exclusively accessible per `# Safety`.
        let br = unsafe { &mut *(&raw mut (*dec).br) };
        // SAFETY: `part0_offset <= data.len() <= isize::MAX` (bounded by the checked splits
        // above), so `data_ptr.add(part0_offset)` stays within `data_ptr`'s live allocation while
        // preserving `data_ptr`'s raw provenance for incremental remapping.
        let part0_ptr = unsafe { data_ptr.add(part0_offset) };
        // SAFETY: `br` is exclusive, and `part0_ptr` shares the address of `part0.as_ptr()`
        // (non-null, readable for `part0.len()` initialized bytes of `data`). The post-call
        // lifetime obligation is propagated via `# Safety`.
        if unsafe { vp8_init_bit_reader(br, part0_ptr, part0.len()) } == 0 {
            return Err((VP8StatusCode::Vp8StatusBitstreamError, c"cannot initialize bitreader"));
        }
        if is_key_frame {
            // SAFETY: `br` was just initialized on live slice `part0`.
            let colorspace = u8::from(unsafe { read_header_bit(br) });
            // SAFETY: `br` remains valid across sequential header bit reads.
            let clamp_type = u8::from(unsafe { read_header_bit(br) });
            // SAFETY: `(*dec).pic_hdr.colorspace` is disjoint from `br` and writable per `# Safety`.
            unsafe { (&raw mut (*dec).pic_hdr.colorspace).write(colorspace) };
            // SAFETY: `(*dec).pic_hdr.clamp_type` is disjoint from `br` and writable per `# Safety`.
            unsafe { (&raw mut (*dec).pic_hdr.clamp_type).write(clamp_type) };
        }
        // SAFETY: `segment_hdr` is disjoint from `br` and `proba.segments`, initialized, and
        // exclusively accessible per `# Safety`.
        let segment_hdr = unsafe { &mut *(&raw mut (*dec).segment_hdr) };
        // SAFETY: `proba.segments` is disjoint from `br` and `segment_hdr`, initialized, and
        // exclusively accessible per `# Safety`.
        let segments = unsafe { &mut *(&raw mut (*dec).proba.segments) };
        // SAFETY: `br` backs live slice `part0`, disjoint from `*dec` fields per `# Safety`.
        if !unsafe { parse_segment_header(br, segment_hdr, segments) } {
            return Err((VP8StatusCode::Vp8StatusBitstreamError, c"cannot parse segment header"));
        }
        // Filter specs.
        // SAFETY: `filter_hdr` is disjoint from `br` and `filter_type`, initialized, and
        // exclusively accessible per `# Safety`.
        let filter_hdr = unsafe { &mut *(&raw mut (*dec).filter_hdr) };
        // SAFETY: `filter_type` is disjoint from `br` and `filter_hdr`, initialized, and
        // exclusively accessible per `# Safety`.
        let filter_type = unsafe { &mut *(&raw mut (*dec).filter_type) };
        // SAFETY: `br` backs live slice `part0`, disjoint from `*dec` fields per `# Safety`.
        if !unsafe { parse_filter_header(br, filter_hdr, filter_type) } {
            return Err((VP8StatusCode::Vp8StatusBitstreamError, c"cannot parse filter header"));
        }
        // SAFETY: `num_parts_minus_one` is disjoint from `br` and `parts`, initialized, and
        // exclusively accessible per `# Safety`.
        let num_parts_minus_one = unsafe { &mut *(&raw mut (*dec).num_parts_minus_one) };
        // SAFETY: `parts` is disjoint from `br` and `num_parts_minus_one`, initialized, and
        // exclusively accessible per `# Safety`.
        let parts = unsafe { &mut *(&raw mut (*dec).parts) };
        // SAFETY: `incremental` is disjoint from active mutable borrows, initialized, and readable
        // with no concurrent mutation per `# Safety`.
        let incremental = unsafe { (&raw const (*dec).incremental).read() };
        // SAFETY: `part_rest_offset + part_rest.len() == data.len() <= isize::MAX`, so
        // `data_ptr.add(part_rest_offset)` stays within `data_ptr`'s live allocation while
        // preserving `data_ptr`'s full raw provenance.
        let part_rest_ptr = unsafe { data_ptr.add(part_rest_offset) };
        // SAFETY: `br` backs live `part0`, and `part_rest_ptr` shares the address of
        // `part_rest.as_ptr()` with raw allocation provenance from `data_ptr`, both disjoint from
        // `*dec` fields per `# Safety`. The post-call lifetime obligation is propagated via
        // `# Safety`.
        let status = unsafe {
            parse_partitions(br, num_parts_minus_one, parts, incremental, part_rest_ptr, part_rest)
        };
        if status != VP8StatusCode::Vp8StatusOk {
            return Err((status, c"cannot parse partitions"));
        }
    }

    // Quantizer change.
    // SAFETY: All field references into `*dec` above have been dropped, `(*dec).br` holds a valid
    // bit reader over live `part0`, and `dec` has exclusive access to its header/quantizer fields.
    unsafe { vp8_parse_quant(dec) };

    // Frame buffer marking.
    if !is_key_frame {
        return Err((VP8StatusCode::Vp8StatusUnsupportedFeature, c"Not a key frame."));
    }

    {
        // SAFETY: Re-borrowed fresh after `vp8_parse_quant` returned; no other reference into
        // `*dec` is live.
        let br = unsafe { &mut *(&raw mut (*dec).br) };
        // Ignore the value of 'update_proba'.
        // SAFETY: `br` remains valid over live slice `part0`.
        let _ = unsafe { read_header_bit(br) };
    }

    // SAFETY: Projected fresh from `dec` after dropping `br` above; `vp8_parse_proba` explicitly
    // permits `br_ptr == &raw mut (*dec).br`.
    let br_ptr = unsafe { &raw mut (*dec).br };
    // SAFETY: No reference into `*dec` is live; `br_ptr` holds valid bit-reader state over live
    // `part0`, and `proba`, `use_skip_proba`, and `skip_p` are initialized and exclusive.
    unsafe { vp8_parse_proba(br_ptr, dec) };

    // Sanitized state.
    // SAFETY: `vp8_parse_proba` has returned; `(*dec).ready` is writable and exclusive.
    unsafe { (&raw mut (*dec).ready).write(true) };
    Ok(())
}

// Topmost call
/// Decode the VP8 frame header. Returns `1` if ok, `0` on error.
/// Note: `io.data` must point to the start of the VP8 frame header.
///
/// # Safety
///
/// - If `dec` is non-null, it must be aligned and point to a live, initialized `VP8Decoder` with
///   exclusive access to its status, header, bit-reader, quantizer, and probability fields (and
///   readable, unmutated `incremental`) for the duration of the call.
/// - If `io` is non-null, it must be aligned, point to a live, initialized `VP8Io` with exclusive
///   access for the duration of the call, and be disjoint from `*dec`.
/// - If `io` is non-null, `4 <= (*io).data_size <= isize::MAX`, and `(*io).data` is non-null,
///   `(*io).data` must be valid for reads of `(*io).data_size` initialized bytes within a single
///   live allocation, disjoint from `*dec` and `*io`, and remain live and unmutated over every
///   byte read during this call and until `(*dec).br` and `(*dec).parts` are cleared,
///   reinitialized, or remapped.
// SAFETY: `prefix!(VP8GetHeaders)` yields the crate's globally unique symbol matching
// `VP8GetHeaders()` in `src/dec/vp8_dec.h`.
#[unsafe(export_name = prefix!(VP8GetHeaders))]
pub unsafe extern "C" fn vp8_get_headers(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    if dec.is_null() {
        return 0;
    }
    // SAFETY: `dec` is non-null (checked above), and `# Safety` guarantees `(*dec).status` is
    // aligned, live, and valid for writes with no concurrent reads or writes during this call.
    unsafe { (&raw mut (*dec).status).write(VP8StatusCode::Vp8StatusOk) };
    // SAFETY: `(*dec).error_msg` is aligned, live, and valid for writes with no concurrent reads
    // or writes during this call per `# Safety`.
    unsafe { (&raw mut (*dec).error_msg).write(c"OK".as_ptr()) };
    if io.is_null() {
        // SAFETY: `dec` is non-null and satisfies `vp8_set_error`'s `# Safety` contract.
        return unsafe {
            vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusInvalidParam,
                c"null VP8Io passed to VP8GetHeaders()".as_ptr(),
            )
        };
    }
    // SAFETY: `io` is non-null (checked above), aligned, live, initialized, exclusively accessible
    // for the call, and disjoint from `*dec` per `# Safety`.
    let io_ref = unsafe { &mut *io };
    let data_ptr = io_ref.data;
    let data_size = io_ref.data_size;
    if data_size < 4 {
        // SAFETY: No reference into `*dec` is live; `dec` satisfies `vp8_set_error`'s contract.
        return unsafe {
            vp8_set_error(dec, VP8StatusCode::Vp8StatusNotEnoughData, c"Truncated header.".as_ptr())
        };
    }
    if data_ptr.is_null() || data_size > isize::MAX as usize {
        // SAFETY: No reference into `*dec` is live; `dec` satisfies `vp8_set_error`'s contract.
        return unsafe {
            vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusInvalidParam,
                c"null or oversized data passed to VP8GetHeaders()".as_ptr(),
            )
        };
    }
    // SAFETY: `data_ptr` is non-null, `u8` has alignment 1, `4 <= data_size <= isize::MAX`
    // (checked above), and `# Safety` guarantees `data_size` initialized readable bytes in one
    // live allocation disjoint from `*dec` and `*io` with no concurrent mutation.
    let data = unsafe { slice::from_raw_parts(data_ptr, data_size) };
    // SAFETY: No reference into `*dec` is live; `dec`, `io_ref`, `data_ptr`, and `data` satisfy
    // `parse_headers`'s `# Safety` contract, retaining `data_ptr`'s raw provenance copied from
    // `io.data` before slicing and propagating the post-call lifetime obligation until `(*dec).br`
    // and `(*dec).parts` are cleared, reinitialized, or remapped.
    match unsafe { parse_headers(dec, io_ref, data_ptr, data) } {
        Ok(()) => 1,
        Err((code, msg)) => {
            // SAFETY: `parse_headers` dropped all references into `*dec`; `dec` satisfies
            // `vp8_set_error`'s contract and `msg` is a `'static` NUL-terminated literal.
            unsafe { vp8_set_error(dec, code, msg.as_ptr()) }
        }
    }
}

//------------------------------------------------------------------------------
// Residual decoding (Paragraph 13.2 / 13.3)

const CAT3: [u8; 3] = [173, 148, 140];
const CAT4: [u8; 4] = [176, 155, 140, 135];
const CAT5: [u8; 5] = [180, 157, 141, 134, 130];
const CAT6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];
const CAT3456: [&[u8]; 4] = [&CAT3, &CAT4, &CAT5, &CAT6];
const ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// # Safety
///
/// `br` must satisfy `read_header_bit`'s internal buffer-validity precondition.
#[inline(always)]
unsafe fn read_coeff_bit<const USE_ALT: bool>(br: &mut VP8BitReader, prob: u8) -> c_int {
    if USE_ALT {
        // SAFETY: Caller guarantees `br` holds valid readable buffer pointers and `COEFFS_LABEL`
        // is a `'static` NUL-terminated C string literal.
        unsafe { vp8_get_bit_alt(br, c_int::from(prob), COEFFS_LABEL) }
    } else {
        // SAFETY: Same `br` and static label invariants as `vp8_get_bit_alt`.
        unsafe { vp8_get_bit(br, c_int::from(prob), COEFFS_LABEL) }
    }
}

#[inline(always)]
fn get_cat_value_local_body<const USE_LZCNT: bool>(
    value: VP8LocalBitVal,
    range: u32,
    bits: c_int,
    br: &mut VP8BitReader,
    p: &VP8ProbaArray,
) -> (VP8LocalBitVal, u64) {
    let mut local_br = VP8LocalBitReader::from_parts(value, range, bits, br);
    let v = if !local_br.get_bit_branch::<USE_LZCNT>(p[6]) {
        if !local_br.get_bit_branch::<USE_LZCNT>(p[7]) {
            5 + local_br.get_bit::<USE_LZCNT>(159)
        } else {
            let hi = local_br.get_bit::<USE_LZCNT>(165);
            let lo = local_br.get_bit::<USE_LZCNT>(145);
            7 + 2 * hi + lo
        }
    } else {
        let bit1 = local_br.get_bit::<USE_LZCNT>(p[8]);
        let bit0 = local_br.get_bit::<USE_LZCNT>(p[9 + bit1 as usize]);
        let cat = (2 * bit1 + bit0) as usize;
        let mut v = 0;
        for &tab in CAT3456[cat] {
            v += v + local_br.get_bit::<USE_LZCNT>(tab);
        }
        v + 3 + (8 << cat)
    };
    local_br.into_packed(v)
}

/// Out-of-line path for coefficients with magnitude >= 5 (CAT1..CAT6, RFC 6386 Section 13.2).
/// Passes and returns bit-reader state in registers to avoid spilling `VP8LocalBitReader` to the
/// stack on the hot path.
#[inline(never)]
fn get_cat_value_local(
    value: VP8LocalBitVal,
    range: u32,
    bits: c_int,
    br: &mut VP8BitReader,
    p: &VP8ProbaArray,
) -> (VP8LocalBitVal, u64) {
    #[cfg(target_arch = "aarch64")]
    {
        get_cat_value_local_body::<true>(value, range, bits, br, p)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        get_cat_value_local_body::<false>(value, range, bits, br, p)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn get_cat_value_local_bmi2(
    value: VP8LocalBitVal,
    range: u32,
    bits: c_int,
    br: &mut VP8BitReader,
    p: &VP8ProbaArray,
) -> (VP8LocalBitVal, u64) {
    get_cat_value_local_body::<true>(value, range, bits, br, p)
}

#[inline(always)]
unsafe fn zero_block_32<const USE_AVX2: bool>(out: *mut i16) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if USE_AVX2 {
        use std::arch::x86_64::{__m256i, _mm256_setzero_si256, _mm256_storeu_si256};
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), _mm256_setzero_si256());
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::{vdupq_n_s16, vst1q_s16};
        unsafe {
            let z = vdupq_n_s16(0);
            vst1q_s16(out, z);
            vst1q_s16(out.add(8), z);
        }
        return;
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        ptr::write_bytes(out, 0, 16);
    }
}

/// Register-cached coefficient decoder matching `get_coeffs` bit-for-bit.
/// When `SKIP_DC` is true, `n` starts at 1 and all decoded coefficients use `dq[1]`.
/// When `LAZY_ZERO` is true, `out` is only zeroed if at least one coefficient is decoded
/// (preserving `out[0]` when `SKIP_DC` is true).
#[inline(always)]
fn get_coeffs_local<
    const SKIP_DC: bool,
    const USE_LZCNT: bool,
    const LAZY_ZERO: bool,
    const USE_AVX2: bool,
>(
    br: &mut VP8LocalBitReader<'_>,
    prob: &[&VP8BandProbas; 17],
    ctx: usize,
    dq: &QuantT,
    mut n: usize,
    out: &mut [i16; 16],
) -> c_int {
    if n >= 16 {
        return 16;
    }
    // SAFETY: `n < 16` and `ctx < 3`.
    let mut p: &VP8ProbaArray = unsafe { prob.get_unchecked(n).probas.get_unchecked(ctx) };
    if LAZY_ZERO {
        if !br.get_bit_branch::<USE_LZCNT>(p[0]) {
            return n as c_int;
        }
        if SKIP_DC {
            let dc0 = out[0];
            unsafe { zero_block_32::<USE_AVX2>(out.as_mut_ptr()) };
            out[0] = dc0;
        } else {
            unsafe { zero_block_32::<USE_AVX2>(out.as_mut_ptr()) };
        }
    }
    let dq1 = dq[1];
    let mut first_checked = LAZY_ZERO;
    while n < 16 {
        if !first_checked {
            if !br.get_bit_branch::<USE_LZCNT>(p[0]) {
                return n as c_int; // previous coeff was last non-zero coeff
            }
        }
        first_checked = false;
        while !br.get_bit_branch::<USE_LZCNT>(p[1]) {
            // sequence of zero coeffs
            n += 1;
            if n == 16 {
                return 16;
            }
            // SAFETY: `n < 16`.
            p = unsafe { prob.get_unchecked(n).probas.get_unchecked(0) };
        }
        // non-zero coeff
        // SAFETY: `n < 16` so `n + 1 <= 16 < 17`.
        let p_ctx = unsafe { &prob.get_unchecked(n + 1).probas };
        let dq_val = if SKIP_DC || n > 0 { dq1 } else { dq[0] };
        let coeff = if !br.get_bit_branch::<USE_LZCNT>(p[2]) {
            p = &p_ctx[1];
            br.get_signed(dq_val)
        } else {
            let v = if !br.get_bit_branch::<USE_LZCNT>(p[3]) {
                if !br.get_bit_branch::<USE_LZCNT>(p[4]) {
                    2
                } else {
                    3 + br.get_bit::<USE_LZCNT>(p[5])
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if USE_AVX2 {
                    br.call_out_of_line(p, |v, r, b, br, p| unsafe {
                        get_cat_value_local_bmi2(v, r, b, br, p)
                    })
                } else {
                    br.call_out_of_line(p, get_cat_value_local)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    br.call_out_of_line(p, get_cat_value_local)
                }
            };
            p = &p_ctx[2];
            br.get_signed(v.wrapping_mul(dq_val))
        };
        // SAFETY: `n < 16` and `ZIGZAG[n] < 16`.
        unsafe {
            *out.get_unchecked_mut(usize::from(*ZIGZAG.get_unchecked(n))) = coeff as i16;
        }
        n += 1;
    }
    16
}

#[inline(always)]
fn parse_y1_blocks<
    const SKIP_DC: bool,
    const USE_LZCNT: bool,
    const LAZY_ZERO: bool,
    const USE_AVX2: bool,
>(
    local_br: &mut VP8LocalBitReader<'_>,
    ac_proba: &[&VP8BandProbas; 17],
    y1_mat: &QuantT,
    coeff_blocks: &mut [[i16; 16]],
    mut tnz: u8,
    mut lnz: u8,
) -> (u32, u8, u8) {
    let first = usize::from(SKIP_DC);
    let mut non_zero_y = 0u32;
    let mut block_idx = 0usize;
    for _y in 0..4 {
        let mut l = (lnz & 1) as c_int;
        let mut nz_coeffs = 0u32;
        for _x in 0..4 {
            let ctx = (l + (tnz & 1) as c_int) as usize;
            // SAFETY: `coeff_blocks` has 24 entries and `block_idx < 16`.
            let block_coeffs = unsafe { coeff_blocks.get_unchecked_mut(block_idx) };
            block_idx += 1;
            let nz = get_coeffs_local::<SKIP_DC, USE_LZCNT, LAZY_ZERO, USE_AVX2>(
                local_br,
                ac_proba,
                ctx,
                y1_mat,
                first,
                block_coeffs,
            );
            l = c_int::from(nz > first as c_int);
            tnz = (tnz >> 1) | ((l as u8) << 7);
            let dc_nz = if !LAZY_ZERO || SKIP_DC || nz > 0 {
                c_int::from(block_coeffs[0] != 0)
            } else {
                0
            };
            nz_coeffs = nz_code_bits(nz_coeffs, nz, dc_nz);
        }
        tnz >>= 4;
        lnz = (lnz >> 1) | ((l as u8) << 7);
        non_zero_y = (non_zero_y << 8) | nz_coeffs;
    }
    (non_zero_y, tnz, lnz)
}

/// See section 13.2: https://datatracker.ietf.org/doc/html/rfc6386#section-13.2
///
/// # Safety
///
/// The caller must ensure `br` satisfies `read_header_bit`'s internal buffer-validity
/// precondition.
#[inline(always)]
unsafe fn get_large_value(br: &mut VP8BitReader, p: &VP8ProbaArray) -> c_int {
    // SAFETY: `br` satisfies `read_coeff_bit`'s contract per `# Safety`, and `vp8_get_bit`
    // yields `0` or `1` so `9 + bit1` is in `9..=10`.
    unsafe {
        if read_coeff_bit::<false>(br, p[3]) == 0 {
            return if read_coeff_bit::<false>(br, p[4]) == 0 {
                2
            } else {
                3 + read_coeff_bit::<false>(br, p[5])
            };
        }
        if read_coeff_bit::<false>(br, p[6]) == 0 {
            return if read_coeff_bit::<false>(br, p[7]) == 0 {
                5 + read_coeff_bit::<false>(br, 159)
            } else {
                let hi = read_coeff_bit::<false>(br, 165);
                let lo = read_coeff_bit::<false>(br, 145);
                7 + 2 * hi + lo
            };
        }
        let bit1 = read_coeff_bit::<false>(br, p[8]);
        let bit0 = read_coeff_bit::<false>(br, p[9 + bit1 as usize]);
        let cat = (2 * bit1 + bit0) as usize;
        let mut v = 0;
        for &tab in CAT3456[cat] {
            v += v + read_coeff_bit::<false>(br, tab);
        }
        v + 3 + (8 << cat)
    }
}

/// Returns the position of the last non-zero coeff plus one. When `USE_ALT` is true, reads tree
/// control bits with `vp8_get_bit_alt` (targeting platforms with slow SSSE3), matching C
/// `GetCoeffsAlt`. Panics if `n < 16` and `ctx >= NUM_CTX`.
///
/// # Safety
///
/// `br` must satisfy `read_header_bit`'s precondition, and its backing buffer must be disjoint
/// from `out`.
unsafe fn get_coeffs<const USE_ALT: bool>(
    br: &mut VP8BitReader,
    prob: &[&VP8BandProbas; 17],
    ctx: usize,
    dq: &QuantT,
    mut n: usize,
    out: &mut [i16; 16],
) -> c_int {
    if !USE_ALT {
        // SAFETY: `br` satisfies `read_header_bit`'s buffer-validity precondition per `# Safety`.
        let mut local_br = unsafe { VP8LocalBitReader::from_br(br) };
        let nz = if n == 1 {
            get_coeffs_local::<true, false, false, false>(&mut local_br, prob, ctx, dq, 1, out)
        } else {
            get_coeffs_local::<false, false, false, false>(&mut local_br, prob, ctx, dq, n, out)
        };
        local_br.write_back();
        return nz;
    }
    if n >= 16 {
        return 16;
    }
    let mut p: &VP8ProbaArray = &prob[n].probas[ctx];
    while n < 16 {
        // SAFETY: `br` satisfies `read_coeff_bit`'s contract per `# Safety`.
        if unsafe { read_coeff_bit::<USE_ALT>(br, p[0]) } == 0 {
            return n as c_int; // previous coeff was last non-zero coeff
        }
        // SAFETY: `br` remains valid across sequential coefficient bit reads.
        while unsafe { read_coeff_bit::<USE_ALT>(br, p[1]) } == 0 {
            // sequence of zero coeffs
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &prob[n & 15].probas[0];
        }
        // non-zero coeff
        let p_ctx = &prob[(n & 15) + 1].probas;
        // SAFETY: `br` remains valid across sequential coefficient bit reads.
        let v = if unsafe { read_coeff_bit::<USE_ALT>(br, p[2]) } == 0 {
            p = &p_ctx[1];
            1
        } else {
            // SAFETY: `br` remains valid across sequential coefficient bit reads.
            let v = unsafe { get_large_value(br, p) };
            p = &p_ctx[2];
            v
        };
        // Note: `vp8_get_signed` is declared safe despite dereferencing `br`'s raw buffer
        // pointers; `# Safety` supplies that precondition and `COEFFS_LABEL` is `'static`.
        let signed = vp8_get_signed(br, v, COEFFS_LABEL);
        out[usize::from(ZIGZAG[n])] = signed.wrapping_mul(dq[usize::from(n > 0)]) as i16;
        n += 1;
    }
    16
}

/// Reborrows a 17-entry array of band-probability pointers as shared references in place without
/// copying the pointer array onto the stack.
///
/// # Safety
///
/// The caller must ensure every entry of `ptrs` is non-null, aligned for `VP8BandProbas`, points
/// to a live, initialized `VP8BandProbas`, and undergoes no mutation for `'proba`.
#[inline(always)]
unsafe fn band_probas_refs<'proba>(
    ptrs: &'proba [*const VP8BandProbas; 17],
) -> &'proba [&'proba VP8BandProbas; 17] {
    const {
        assert!(size_of::<[*const VP8BandProbas; 17]>() == size_of::<[&VP8BandProbas; 17]>());
        assert!(align_of::<[*const VP8BandProbas; 17]>() == align_of::<[&VP8BandProbas; 17]>());
    }
    // SAFETY: `VP8BandProbas` is `Sized`, so `*const VP8BandProbas` and `&'proba VP8BandProbas`
    // share identical size, alignment, and pointer ABI (Rust Reference, Type Layout - Pointer
    // Types), and homogeneous arrays `[T; 17]` lay elements out contiguously without extra padding
    // (checked by the `const` assertions above). `ptrs` points to a live array immutable for
    // `'proba`, and `# Safety` guarantees every element satisfies `&'proba VP8BandProbas` validity
    // (non-null, aligned, live, initialized, and unmutated for `'proba`).
    unsafe { &*ptr::from_ref(ptrs).cast::<[&'proba VP8BandProbas; 17]>() }
}

#[inline(always)]
fn nz_code_bits(mut nz_coeffs: u32, nz: c_int, dc_nz: c_int) -> u32 {
    nz_coeffs <<= 2;
    nz_coeffs |= if (nz > 3) {
        3
    } else if (nz > 1) {
        2
    } else {
        dc_nz as u32
    };
    nz_coeffs
}

/// # Safety
///
/// The caller must ensure that for the duration of this call:
/// - `dec` is non-null, aligned for `VP8Decoder`, and points to a live `VP8Decoder` whose
///   `proba.bands_ptr`, `dqm`, `mb_x`, `mb_data`, and `mb_info` fields are initialized, readable,
///   and not concurrently mutated, and are disjoint from `mb`, `(*dec).mb_info.offset(-1)`,
///   `(*dec).mb_data.add((*dec).mb_x as usize)`, and `token_br` (`token_br` may point into
///   `(*dec).parts`).
/// - `(*dec).mb_x >= 0`; `(*dec).mb_info` and `left_mb = (*dec).mb_info.offset(-1)` lie within the
///   same live allocation; and `(*dec).mb_data` and `block = (*dec).mb_data.add((*dec).mb_x as
///   usize)` lie within the same live allocation with byte offset `<= isize::MAX` and no
///   wraparound.
/// - `mb` and `left_mb` are non-null, aligned for `VP8MB`, point to live, initialized `VP8MB`
///   values valid for reads and writes with no concurrent access, and are disjoint from `block`,
///   the pointees of `(*dec).proba.bands_ptr`, `(*dec).dqm`, `token_br`, and `token_br`'s backing
///   buffer. (When `(*block).is_i4x4 == 0`, `(*mb).nz_dc` and `(*left_mb).nz_dc` must be in
///   `0..=1` to avoid panicking on `ctx >= NUM_CTX`.)
/// - `block` is non-null, aligned for `VP8MBData`, lies within a single live allocation with
///   exclusive access, and is disjoint from the pointees of `(*dec).proba.bands_ptr`,
///   `(*dec).dqm`, `mb`, `left_mb`, `token_br`, and `token_br`'s backing buffer. `(*block).segment`
///   and `(*block).is_i4x4` are initialized and readable (`(*block).segment < NUM_MB_SEGMENTS`),
///   and `(*block).coeffs` (`[i16; 384]`, 768 bytes), `(*block).non_zero_y`,
///   `(*block).non_zero_uv`, and `(*block).dither` are valid for writes.
/// - Every pointer in all four 17-entry rows of `(*dec).proba.bands_ptr` is non-null, aligned, and
///   points to a live, initialized `VP8BandProbas` value that is not mutated for this call.
/// - `token_br` is non-null, aligned for `VP8BitReader`, points to a live, initialized
///   `VP8BitReader` with exclusive access, and satisfies `read_header_bit`'s internal
///   buffer-validity precondition, with its backing buffer disjoint from `mb`, `left_mb`, and all
///   written fields of `*block`.
/// - When `(*block).is_i4x4 == 0` and `transform_wht` is `Some(f)`, invoking `f(in_, out)` with a
///   pointer to 16 initialized readable `i16` values and a disjoint, aligned pointer to 384
///   initialized writable `i16` values (`(*block).coeffs`) is sound and accesses no other borrowed
///   state during the call.
/// Inner residual parser operating on a caller-owned `VP8LocalBitReader` and pre-resolved
/// band-probability tables so `parse_frame` can keep bit-reader state in registers across an
/// entire macroblock row.
///
/// # Safety
///
/// Caller must uphold the same `mb`, `left_mb`, `block`, `dqm`, probability-table, and
/// `transform_wht` validity/disjointness preconditions as `parse_residuals`.
#[must_use]
#[inline(always)]
unsafe fn parse_residuals_local<const USE_LZCNT: bool, const LAZY_ZERO: bool, const USE_AVX2: bool>(
    local_br: &mut VP8LocalBitReader<'_>,
    y2_proba: &[&VP8BandProbas; 17],
    y1_ac_proba: &[&VP8BandProbas; 17],
    y1_i4_proba: &[&VP8BandProbas; 17],
    uv_proba: &[&VP8BandProbas; 17],
    dqm: &[VP8QuantMatrix; NUM_MB_SEGMENTS as usize],
    mb: *mut VP8MB,
    left_mb: *mut VP8MB,
    block: *mut VP8MBData,
    transform_wht: VP8WHT,
) -> bool {
    // SAFETY: `block`, `mb`, and `left_mb` are valid, aligned, disjoint pointers per `# Safety`.
    let (segment, is_i4x4, mb_nz, left_nz, coeffs) = unsafe {
        let segment = (&raw const (*block).segment).read();
        let is_i4x4 = (&raw const (*block).is_i4x4).read();
        let mb_nz = (&raw const (*mb).nz).read();
        let left_nz = (&raw const (*left_mb).nz).read();
        let coeffs_ptr = &raw mut (*block).coeffs;
        if !LAZY_ZERO {
            ptr::write_bytes(coeffs_ptr, 0, 1);
        }
        (segment, is_i4x4, mb_nz, left_nz, &mut *coeffs_ptr)
    };
    let q = unsafe { dqm.get_unchecked(usize::from(segment)) };
    let (non_zero_y, tnz, lnz) = if is_i4x4 == 0 {
        // parse DC
        let mut dc = [0i16; 16];
        // SAFETY: `mb` and `left_mb` are valid, aligned, initialized, and disjoint per `# Safety`.
        let ctx = unsafe {
            usize::from((&raw const (*mb).nz_dc).read())
                + usize::from((&raw const (*left_mb).nz_dc).read())
        };
        let nz = get_coeffs_local::<false, USE_LZCNT, false, USE_AVX2>(
            local_br, y2_proba, ctx, &q.y2_mat, 0, &mut dc,
        );
        let nz_dc = u8::from(nz > 0);
        // SAFETY: `(*left_mb).nz_dc` and `(*mb).nz_dc` are valid, aligned, writable, and disjoint.
        unsafe {
            (&raw mut (*left_mb).nz_dc).write(nz_dc);
            (&raw mut (*mb).nz_dc).write(nz_dc);
        }
        if nz > 1 {
            // more than just the DC -> perform the full transform
            let wht = transform_wht.expect("VP8TransformWHT is not available");
            unsafe { wht(dc.as_ptr(), coeffs.as_mut_ptr()) };
        } else {
            // only DC is non-zero -> inlined simplified transform
            let dc0 = ((dc[0] as c_int + 3) >> 3) as i16;
            for slot in coeffs[..16 * 16].iter_mut().step_by(16) {
                *slot = dc0;
            }
        }
        let (coeff_blocks, _) = coeffs.as_chunks_mut::<16>();
        parse_y1_blocks::<true, USE_LZCNT, LAZY_ZERO, USE_AVX2>(
            local_br,
            y1_ac_proba,
            &q.y1_mat,
            coeff_blocks,
            mb_nz & 0x0f,
            left_nz & 0x0f,
        )
    } else {
        let (coeff_blocks, _) = coeffs.as_chunks_mut::<16>();
        parse_y1_blocks::<false, USE_LZCNT, LAZY_ZERO, USE_AVX2>(
            local_br,
            y1_i4_proba,
            &q.y1_mat,
            coeff_blocks,
            mb_nz & 0x0f,
            left_nz & 0x0f,
        )
    };
    let (coeff_blocks, _) = coeffs.as_chunks_mut::<16>();
    if LAZY_ZERO {
        // Inline zeroing of the 8 UV blocks (256 bytes = 8 AVX2 stores, no memset/vzeroupper)
        // so `do_uv_transform(do_two = 1)` always sees zeroed sibling blocks.
        for bi in 16..24 {
            unsafe { zero_block_32::<USE_AVX2>(coeff_blocks.get_unchecked_mut(bi).as_mut_ptr()) };
        }
    }
    let mut block_idx = 16usize;
    let mut non_zero_uv = 0u32;
    let mut out_t_nz = tnz as u32;
    let mut out_l_nz = (lnz as u32) >> 4;

    for ch in (0..4).step_by(2) {
        let mut nz_coeffs = 0u32;
        let mut tnz = mb_nz >> (4 + ch);
        let mut lnz = left_nz >> (4 + ch);
        for _y in 0..2 {
            let mut l = (lnz & 1) as c_int;
            for _x in 0..2 {
                let ctx = (l + (tnz & 1) as c_int) as usize;
                let block_coeffs = unsafe { coeff_blocks.get_unchecked_mut(block_idx) };
                block_idx += 1;
                let nz = get_coeffs_local::<false, USE_LZCNT, false, USE_AVX2>(
                    local_br,
                    uv_proba,
                    ctx,
                    &q.uv_mat,
                    0,
                    block_coeffs,
                );
                l = c_int::from(nz > 0);
                tnz = (tnz >> 1) | (l << 3) as u8;
                nz_coeffs = nz_code_bits(nz_coeffs, nz, c_int::from(block_coeffs[0] != 0));
            }
            tnz >>= 2;
            lnz = (lnz >> 1) | ((l as u8) << 5);
        }
        // Note: we don't really need the per-4x4 details for U/V blocks.
        non_zero_uv |= nz_coeffs << (4 * ch);
        out_t_nz |= ((tnz as u32) << 4) << ch;
        out_l_nz |= ((lnz as u32) & 0xf0) << ch;
    }

    // We look at the mode-code of each block and check if some blocks have less
    // than three non-zero coeffs (code < 2). This is to avoid dithering flat and
    // empty blocks.
    let dither = if (non_zero_uv & 0xaaaa) != 0 { 0 } else { q.dither as u8 };
    // SAFETY: `mb`, `left_mb`, and `block` fields are valid, aligned, writable, and disjoint
    // from all other live borrows per `# Safety`.
    unsafe {
        (&raw mut (*mb).nz).write(out_t_nz as u8);
        (&raw mut (*left_mb).nz).write(out_l_nz as u8);
        (&raw mut (*block).non_zero_y).write(non_zero_y);
        (&raw mut (*block).non_zero_uv).write(non_zero_uv);
        (&raw mut (*block).dither).write(dither);
    }

    (non_zero_y | non_zero_uv) == 0 // will be used for further optimization
}

#[must_use]
unsafe fn parse_residuals(
    dec: *mut VP8Decoder,
    mb: *mut VP8MB,
    token_br: *mut VP8BitReader,
    transform_wht: VP8WHT,
) -> bool {
    // SAFETY: Caller's `# Safety` contract guarantees `token_br`, `dec`, `mb`, `left_mb`,
    // `block`, `bands`, and `dqm` are valid, aligned, initialized, and mutually disjoint.
    unsafe {
        let mut local_br = VP8LocalBitReader::from_br(&mut *token_br);
        let bands = &*(&raw const (*dec).proba.bands_ptr);
        let y2_proba = band_probas_refs(&bands[1]);
        let y1_ac_proba = band_probas_refs(&bands[0]);
        let y1_i4_proba = band_probas_refs(&bands[3]);
        let uv_proba = band_probas_refs(&bands[2]);
        let dqm = &*(&raw const (*dec).dqm);
        let mb_x = (&raw const (*dec).mb_x).read();
        let block = (&raw const (*dec).mb_data).read().add(mb_x as usize);
        let left_mb = (&raw const (*dec).mb_info).read().offset(-1);
        let res = parse_residuals_local::<false, false, false>(
            &mut local_br,
            y2_proba,
            y1_ac_proba,
            y1_i4_proba,
            uv_proba,
            dqm,
            mb,
            left_mb,
            block,
            transform_wht,
        );
        local_br.write_back();
        res
    }
}

//------------------------------------------------------------------------------
// Main loop

/// Decode one macroblock with an explicit WHT kernel. Returns false if there is not enough data.
///
/// # Safety
///
/// - `dec` must be non-null, aligned, and point to a valid, initialized `VP8Decoder` with
///   exclusive mutable access for the macroblock state accessed by this call and no concurrent
///   mutation of any read fields (which must be disjoint from the `mb_info` and `mb_data` entries
///   and `token_br`).
/// - `(*dec).mb_x` must be non-negative and in bounds within the same live allocations (byte
///   offsets `<= isize::MAX`, no wraparound) such that `(*dec).mb_info.offset(-1)`,
///   `(*dec).mb_info.add((*dec).mb_x as usize)`, and `(*dec).mb_data.add((*dec).mb_x as usize)`
///   point to valid, aligned, initialized, disjoint `VP8MB` / `VP8MBData` entries (with
///   `(*block).segment < NUM_MB_SEGMENTS` and `(*block).is_i4x4` in `0..=1`), and if
///   `(*dec).filter_type > 0`, `(*dec).f_info.add((*dec).mb_x as usize)` points to a valid,
///   aligned, writable `VP8FInfo`.
/// - All 17 pointers in each row of `(*dec).proba.bands_ptr` must be non-null, aligned, point to
///   live, initialized `VP8BandProbas` immutable for the call and disjoint from mutated macroblock
///   state, `(*dec).dqm` must be initialized and disjoint from mutated macroblock state,
///   `(*block).coeffs` must be valid for writes, and both `(*mb).nz_dc` and `(*left).nz_dc` must
///   be in `0..=1` when `!skip`.
/// - `token_br` must be non-null, aligned, and point to a valid, initialized `VP8BitReader`
///   with exclusive access (holding live, readable, unmutated `buf`/`buf_end`/`buf_max` pointers;
///   `token_br` may point into `(*dec).parts`), with `token_br` and its backing buffer not
///   aliasing `mb`, `left`, or any `VP8Decoder` / `VP8MBData` field accessed here or in
///   `parse_residuals`.
/// - `transform_wht` must be `Some(f)` where `f` is safe to invoke on a 16-`i16` DC block and a
///   disjoint, aligned 384-`i16` `(*block).coeffs` buffer without accessing any other borrowed
///   state during the call.
#[must_use]
pub(crate) unsafe fn decode_mb_with_wht(
    dec: *mut VP8Decoder,
    token_br: *mut VP8BitReader,
    transform_wht: VP8WHT,
) -> c_int {
    unsafe {
        let left = (*dec).mb_info.offset(-1);
        let mb = (*dec).mb_info.add((*dec).mb_x as usize);
        let block = (*dec).mb_data.add((*dec).mb_x as usize);
        let mut skip = (*dec).use_skip_proba && ((*block).skip != 0);

        if !skip {
            // SAFETY: No Rust reference into `*dec`, `mb`, `left`, `block`, or `token_br` is live,
            // `mb` equals `(*dec).mb_info.add((*dec).mb_x as usize)`, and `# Safety` supplies all
            // validity, bounds, disjointness, buffer-liveness, and `transform_wht` preconditions
            // required by `parse_residuals`.
            skip = parse_residuals(dec, mb, token_br, transform_wht);
        } else {
            (*mb).nz = 0;
            (*left).nz = 0;
            if (*block).is_i4x4 == 0 {
                (*mb).nz_dc = 0;
                (*left).nz_dc = 0;
            }
            (*block).non_zero_y = 0;
            (*block).non_zero_uv = 0;
            (*block).dither = 0;
        }

        if (*dec).filter_type > 0 {
            // store filter info
            let finfo = (*dec).f_info.add((*dec).mb_x as usize);
            *finfo =
                (*dec).fstrengths[(*block).segment as usize][(*block).is_i4x4 as usize].clone();
            (*finfo).f_inner |= if !skip { 1 } else { 0 };
        }

        if (*token_br).eof == 0 {
            1
        } else {
            0
        }
    }
}

/// Decode one macroblock. Returns false if there is not enough data.
///
/// # Safety
///
/// `dec` and `token_br` must satisfy all `VP8Decoder` and `VP8BitReader` preconditions required
/// by `decode_mb_with_wht`.
#[must_use]
pub unsafe fn vp8_decode_mb(dec: *mut VP8Decoder, token_br: *mut VP8BitReader) -> c_int {
    // SAFETY: Caller upholds all `dec` and `token_br` preconditions of `vp8_decode_mb` (which
    // match those of `decode_mb_with_wht`), and `vp8_dec_dsp().transform_wht` is populated with
    // a valid WHT kernel safe for a 16-`i16` DC input and 384-`i16` coefficient output buffer.
    unsafe { decode_mb_with_wht(dec, token_br, vp8_dec_dsp().transform_wht) }
}

/// To be called at the start of a new scanline, to initialize predictors.
pub unsafe fn vp8_init_scanline(dec: *mut VP8Decoder) {
    unsafe {
        let left = (*dec).mb_info.offset(-1);
        (*left).nz = 0;
        (*left).nz_dc = 0;
        memset((*dec).intra_l.as_mut_ptr() as *mut c_void, B_DC_PRED, size_of_val(&(*dec).intra_l));
        (*dec).mb_x = 0;
    }
}

#[inline(always)]
unsafe fn parse_mb_row_tokens<const USE_LZCNT: bool, const LAZY_ZERO: bool, const USE_AVX2: bool>(
    dec: *mut VP8Decoder,
    part_idx: usize,
    transform_wht: VP8WHT,
) -> bool {
    unsafe {
        let mb_w = (*dec).mb_w;
        let mut mb_x = (*dec).mb_x;
        let mut row_eof = false;
        if mb_x < mb_w {
            let token_br = &mut *(&raw mut (*dec).parts[part_idx]);
            let mut local_br = VP8LocalBitReader::from_br(token_br);
            let bands = &*(&raw const (*dec).proba.bands_ptr);
            let y2_proba = band_probas_refs(&bands[1]);
            let y1_ac_proba = band_probas_refs(&bands[0]);
            let y1_i4_proba = band_probas_refs(&bands[3]);
            let uv_proba = band_probas_refs(&bands[2]);
            let dqm = &*(&raw const (*dec).dqm);
            let fstrengths = &*(&raw const (*dec).fstrengths);
            let mb_info = (&raw const (*dec).mb_info).read();
            let left = mb_info.offset(-1);
            let mb_data = (&raw const (*dec).mb_data).read();
            let f_info = (&raw const (*dec).f_info).read();
            let use_skip_proba = (&raw const (*dec).use_skip_proba).read();
            let filter_type = (&raw const (*dec).filter_type).read();
            while mb_x < mb_w {
                let idx = mb_x as usize;
                let mb = mb_info.add(idx);
                let block = mb_data.add(idx);
                let mut skip = use_skip_proba && ((*block).skip != 0);
                if !skip {
                    skip = parse_residuals_local::<USE_LZCNT, LAZY_ZERO, USE_AVX2>(
                        &mut local_br,
                        y2_proba,
                        y1_ac_proba,
                        y1_i4_proba,
                        uv_proba,
                        dqm,
                        mb,
                        left,
                        block,
                        transform_wht,
                    );
                } else {
                    (*mb).nz = 0;
                    (*left).nz = 0;
                    if (*block).is_i4x4 == 0 {
                        (*mb).nz_dc = 0;
                        (*left).nz_dc = 0;
                    }
                    (*block).non_zero_y = 0;
                    (*block).non_zero_uv = 0;
                    (*block).dither = 0;
                }
                if filter_type > 0 {
                    let finfo = f_info.add(idx);
                    *finfo =
                        fstrengths[(*block).segment as usize][(*block).is_i4x4 as usize].clone();
                    (*finfo).f_inner |= u8::from(!skip);
                }
                if local_br.eof() != 0 {
                    row_eof = true;
                    break;
                }
                mb_x += 1;
            }
            local_br.write_back();
            (*dec).mb_x = mb_x;
        }
        row_eof
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn parse_mb_row_tokens_bmi2(
    dec: *mut VP8Decoder,
    part_idx: usize,
    transform_wht: VP8WHT,
) -> bool {
    // SAFETY: Caller guarantees `dec`, `part_idx`, and `transform_wht` satisfy `parse_mb_row_tokens`
    // preconditions, and this function is only invoked after runtime BMI2+LZCNT+AVX2 detection.
    unsafe { parse_mb_row_tokens::<true, true, true>(dec, part_idx, transform_wht) }
}

#[must_use]
unsafe fn parse_frame(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    let transform_wht = vp8_dec_dsp().transform_wht;
    #[cfg(target_arch = "x86_64")]
    let use_bmi2 = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt");
    unsafe {
        (*dec).mb_y = 0;
        while (*dec).mb_y < (*dec).br_mb_y {
            // Parse bitstream for this row.
            let part_idx = (*dec).mb_y as usize & (*dec).num_parts_minus_one as usize;
            if vp8_parse_intra_mode_row(&raw mut (*dec).br, dec) == 0 {
                // Not in C: idle the row worker first, since finish_row() may call vp8_set_error()
                // concurrently (b/577089369).
                // SAFETY: `dec` is valid and aligned (`parse_frame` precondition) and `mt_method`
                // is immutable during frame parsing. `WebPGetWorkerInterface()` returns a non-null,
                // aligned, `'static` pointer immutable during decoding, and `.sync` is copied by
                // value without holding a reference across the call. When `mt_method > 0`,
                // `(*dec).worker` was initialized in `vp8_init_frame`, `&raw mut` avoids creating
                // an aliasing `&mut` while the worker may be running, and `sync` waits on the
                // worker mutex so the worker is idle (giving exclusive access to `dec`'s error
                // fields) before `vp8_set_error` runs on either exit path.
                if (*dec).mt_method > 0
                    && ((*WebPGetWorkerInterface()).sync.expect("sync hook is not available"))(
                        &raw mut (*dec).worker,
                    ) == 0
                {
                    return vp8_set_error(
                        dec,
                        VP8StatusCode::Vp8StatusUserAbort,
                        c"Output aborted.".as_ptr(),
                    );
                }
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusNotEnoughData,
                    c"Premature end-of-partition0 encountered.".as_ptr(),
                );
            }
            #[cfg(target_arch = "x86_64")]
            let row_eof = if use_bmi2 {
                parse_mb_row_tokens_bmi2(dec, part_idx, transform_wht)
            } else {
                parse_mb_row_tokens::<false, true, false>(dec, part_idx, transform_wht)
            };
            #[cfg(target_arch = "aarch64")]
            let row_eof = parse_mb_row_tokens::<true, true, false>(dec, part_idx, transform_wht);
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let row_eof = parse_mb_row_tokens::<false, true, false>(dec, part_idx, transform_wht);
            if row_eof {
                // Not in C: idle the row worker first, since finish_row() may call
                // vp8_set_error() concurrently (b/577089369).
                // SAFETY: Same invariants and worker-idling postcondition as the `sync` +
                // `vp8_set_error` path in the intra-mode check above.
                if (*dec).mt_method > 0
                    && ((*WebPGetWorkerInterface()).sync.expect("sync hook is not available"))(
                        &raw mut (*dec).worker,
                    ) == 0
                {
                    return vp8_set_error(
                        dec,
                        VP8StatusCode::Vp8StatusUserAbort,
                        c"Output aborted.".as_ptr(),
                    );
                }
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusNotEnoughData,
                    c"Premature end-of-file encountered.".as_ptr(),
                );
            }
            vp8_init_scanline(dec); // Prepare for next scanline

            // Reconstruct, filter and emit the row.
            if vp8_process_row(dec, io) == 0 {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusUserAbort,
                    c"Output aborted.".as_ptr(),
                );
            }

            (*dec).mb_y += 1;
        }
        if ((*dec).mt_method > 0) {
            // Collect the last row's put(), which may have aborted.
            // SAFETY: Same invariants and worker-idling postcondition as the `sync` +
            // `vp8_set_error` path above (`dec` is valid, `WebPGetWorkerInterface().sync` is
            // copied by value, `&raw mut (*dec).worker` avoids aliasing while running, and
            // `sync` idles the worker before `vp8_set_error`).
            if ((*WebPGetWorkerInterface()).sync.expect("sync hook is not available"))(
                &raw mut (*dec).worker,
            ) == 0
            {
                return vp8_set_error(
                    dec,
                    VP8StatusCode::Vp8StatusUserAbort,
                    c"Output aborted.".as_ptr(),
                );
            }
        }

        1
    }
}

// Main entry point
/// Decode a picture. Will call vp8_get_headers() if it wasn't done already.
/// Returns false in case of error.
#[must_use]
#[unsafe(export_name = prefix!(VP8Decode))]
pub unsafe extern "C" fn vp8_decode(dec: *mut VP8Decoder, io: *mut VP8Io) -> c_int {
    unsafe {
        let mut ok = 0;
        if dec.is_null() {
            return 0;
        }
        if io.is_null() {
            return vp8_set_error(
                dec,
                VP8StatusCode::Vp8StatusInvalidParam,
                c"NULL VP8Io parameter in VP8Decode().".as_ptr(),
            );
        }

        if !(*dec).ready {
            if vp8_get_headers(dec, io) == 0 {
                return 0;
            }
        }
        debug_assert!((*dec).ready);

        // Finish setting up the decoding parameter. Will call (*io).setup().
        ok = if (vp8_enter_critical(dec, io) == VP8StatusCode::Vp8StatusOk) { 1 } else { 0 };
        if ok != 0 {
            // good to go.
            // Will allocate memory and prepare everything.
            ok = vp8_init_frame(dec, io);

            // Main decoding loop
            if ok != 0 {
                ok = parse_frame(dec, io)
            };

            // Exit.
            ok &= vp8_exit_critical(dec, io);
        }

        if ok == 0 {
            vp8_clear(dec);
            return 0;
        }

        (*dec).ready = false;
        ok
    }
}

/// Resets the decoder in its initial state, reclaiming memory.
/// Not a mandatory call between calls to vp8_decode().
#[unsafe(export_name = prefix!(VP8Clear))]
pub unsafe extern "C" fn vp8_clear(dec: *mut VP8Decoder) {
    if dec.is_null() {
        return;
    }
    let dec = unsafe { dec.as_mut().expect("dec is null") };
    unsafe {
        ((*WebPGetWorkerInterface()).end.expect("end hook is not available"))(&mut dec.worker);
        webp_deallocate_alpha_memory(dec);
    }
    webp_safe_free(dec.mem);
    dec.mem = ptr::null_mut();
    dec.mem_size = 0;
    dec.br = VP8BitReader::default();
    dec.ready = false;
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::dec::{
        vp8_check_signature, vp8_delete, vp8_get_headers, vp8_get_info, vp8_init_io,
        vp8_init_io_internal, vp8_new, vp8_set_error, vp8_status, vp8_status_message,
        vp8l_check_signature, vp8l_get_info, VP8Io, WebPGetDecoderVersion, DEC_MAJ_VERSION,
        DEC_MIN_VERSION, DEC_REV_VERSION,
    };
    use crate::webp::decode::{VP8StatusCode, WEBP_DECODER_ABI_VERSION};
    use crate::webp::format_constants::VP8L_MAGIC_BYTE;
    use googletest::prelude::*;
    use libc::{c_char, c_int};
    use std::ffi::CStr;
    use std::ptr;

    #[gtest]
    fn test_vp8_check_signature() -> Result<()> {
        let valid_data: [u8; 4] = [0x9d, 0x01, 0x2a, 0x01];
        let invalid_data: [u8; 4] = [0x00, 0x00, 0x00, 0x00];
        unsafe {
            verify_eq!(vp8_check_signature(valid_data.as_ptr(), 4), 1)?;
            verify_eq!(vp8_check_signature(invalid_data.as_ptr(), 4), 0)?;
            verify_eq!(vp8_check_signature(valid_data.as_ptr(), 2), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8l_check_signature() -> Result<()> {
        let valid_data: [u8; 5] = [VP8L_MAGIC_BYTE, 0x00, 0x00, 0x00, 0x00];
        let invalid_data: [u8; 5] = [0x00, 0x00, 0x00, 0x00, 0x00];
        unsafe {
            verify_eq!(vp8l_check_signature(valid_data.as_ptr(), 5), 1)?;
            verify_eq!(vp8l_check_signature(invalid_data.as_ptr(), 5), 0)?;
            verify_eq!(vp8l_check_signature(valid_data.as_ptr(), 4), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_info() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        // Valid header
        let valid_data: [u8; 10] = [0xb0, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00];
        unsafe {
            verify_eq!(vp8_get_info(valid_data.as_ptr(), 10, 10, &mut width, &mut height), 1)?;
            verify_eq!(width, 1)?;
            verify_eq!(height, 1)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8l_get_info() -> Result<()> {
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let mut has_alpha: c_int = 0;
        // Valid VP8L header
        let valid_data: [u8; 5] = [VP8L_MAGIC_BYTE, 0x00, 0x00, 0x00, 0x00];
        unsafe {
            verify_eq!(
                vp8l_get_info(valid_data.as_ptr(), 5, &mut width, &mut height, &mut has_alpha),
                1
            )?;
            verify_eq!(width, 1)?;
            verify_eq!(height, 1)?;
            verify_eq!(has_alpha, 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_new_delete() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;
            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_status() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusOk)?;
            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_init_io() -> Result<()> {
        let mut io = VP8Io { width: 123, ..Default::default() };
        verify_eq!(vp8_init_io(&mut io), 1)?;
        verify_eq!(io.width, 0)?;
        unsafe {
            verify_eq!(vp8_init_io_internal(ptr::null_mut(), WEBP_DECODER_ABI_VERSION), 1)?;
            verify_eq!(vp8_init_io_internal(&mut io, 0x0100), 0)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_insufficient_data() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            verify_eq!(vp8_init_io(&mut io), 1)?;

            let data: [u8; 3] = [0; 3];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusNotEnoughData)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_bad_signature() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            verify_eq!(vp8_init_io(&mut io), 1)?;

            // 3 bytes tag, 3 bytes signature, 4 bytes width/height
            let data: [u8; 10] = [
                0xb0, 0x00, 0x00, // valid frame tag
                0x00, 0x00, 0x00, // invalid signature
                0x01, 0x00, 0x01, 0x00,
            ];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusBitstreamError)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_success() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            verify_eq!(vp8_init_io(&mut io), 1)?;

            // A minimal valid WebP header.
            let data: [u8; 30] = [
                0x90, 0x00, 0x00, // VP8 frame tag
                0x9d, 0x01, 0x2a, // VP8 signature
                0x01, 0x00, 0x01, 0x00, // width and height
                // Followed by partition data
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ];

            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 1)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusOk)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_invalid_profile() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            verify_eq!(vp8_init_io(&mut io), 1)?;

            let data: [u8; 10] = [
                0x98, 0x00, 0x00, // Invalid profile (>3)
                0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00,
            ];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusBitstreamError)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_frame_not_showable() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let mut io: VP8Io = std::mem::zeroed();
            verify_eq!(vp8_init_io(&mut io), 1)?;

            let data: [u8; 10] = [
                0x80, 0x00, 0x00, // Frame not showable (bit 4 is 0)
                0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00,
            ];
            io.data = data.as_ptr();
            io.data_size = data.len();

            let ok = vp8_get_headers(dec, &mut io);
            verify_eq!(ok, 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusUnsupportedFeature)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_get_decoder_version() -> Result<()> {
        // DEC_MAJ_VERSION = 1, DEC_MIN_VERSION = 5, DEC_REV_VERSION = 0
        // from src/dec/vp8i_dec.rs
        let expected_version = (DEC_MAJ_VERSION << 16) | (DEC_MIN_VERSION << 8) | DEC_REV_VERSION;
        verify_eq!(WebPGetDecoderVersion() as u32, expected_version)?;
        Ok(())
    }

    #[gtest]
    fn test_vp8_status_message() -> Result<()> {
        unsafe {
            let dec = vp8_new();
            verify_false!(dec.is_null())?;

            let msg = vp8_status_message(dec);
            let s = CStr::from_ptr(msg);
            verify_eq!(s, c"OK")?;

            vp8_set_error(dec, VP8StatusCode::Vp8StatusBitstreamError, c"bitstream error".as_ptr());

            let msg = vp8_status_message(dec);
            let s = CStr::from_ptr(msg);
            verify_eq!(s, c"bitstream error")?;

            vp8_delete(dec);

            let msg = vp8_status_message(ptr::null_mut());
            let s = CStr::from_ptr(msg);
            verify_eq!(s, c"no object")?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_check_signature_null_and_exact_length() -> Result<()> {
        let exact: [u8; 3] = [0x9d, 0x01, 0x2a];
        // SAFETY: Null pointer calls return early; `exact` has 3 readable bytes.
        unsafe {
            verify_eq!(vp8_check_signature(ptr::null(), 0), 0)?;
            verify_eq!(vp8_check_signature(ptr::null(), 3), 0)?;
            verify_eq!(vp8_check_signature(exact.as_ptr(), exact.len()), 1)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_info_guards_and_null_outputs() -> Result<()> {
        let valid: [u8; 10] = [0xb0, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x05, 0x00, 0x07, 0x00];
        let mut width: c_int = -1;
        let mut height: c_int = -1;
        // SAFETY: Null pointers are accepted; `valid` holds 10 readable bytes and `width`/`height`
        // are aligned stack locals disjoint from `valid`.
        unsafe {
            verify_eq!(vp8_get_info(ptr::null(), 10, 10, &mut width, &mut height), 0)?;
            verify_eq!(vp8_get_info(valid.as_ptr(), 10, 5, &mut width, &mut height), 0)?;
            verify_eq!(width, -1)?;
            verify_eq!(height, -1)?;
            verify_eq!(vp8_get_info(valid.as_ptr(), 10, 10, ptr::null_mut(), ptr::null_mut()), 1)?;
        }
        Ok(())
    }

    #[gtest]
    fn test_vp8_get_headers_null_and_oversized_data() -> Result<()> {
        // SAFETY: `vp8_new` allocates a fresh decoder; `vp8_get_headers` guards null and oversized
        // `io.data` fields before reading.
        unsafe {
            verify_eq!(vp8_get_headers(ptr::null_mut(), ptr::null_mut()), 0)?;
            verify_eq!(
                vp8_set_error(ptr::null_mut(), VP8StatusCode::Vp8StatusInvalidParam, c"x".as_ptr()),
                0
            )?;
            let dec = vp8_new();
            verify_false!(dec.is_null())?;
            verify_eq!(vp8_get_headers(dec, ptr::null_mut()), 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusInvalidParam)?;
            let mut io = VP8Io::default();
            verify_eq!(vp8_get_headers(dec, &mut io), 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusNotEnoughData)?;

            io.data = ptr::null();
            for short_len in [1, 3] {
                io.data_size = short_len;
                verify_eq!(vp8_get_headers(dec, &mut io), 0)?;
                verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusNotEnoughData)?;
            }

            io.data_size = 4;
            verify_eq!(vp8_get_headers(dec, &mut io), 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusInvalidParam)?;

            let byte = 0u8;
            io.data = &byte;
            io.data_size = (isize::MAX as usize) + 1;
            verify_eq!(vp8_get_headers(dec, &mut io), 0)?;
            verify_eq!(vp8_status(dec), VP8StatusCode::Vp8StatusInvalidParam)?;

            vp8_delete(dec);
        }
        Ok(())
    }

    #[gtest]
    fn test_get_coeffs_fast_alt_parity_and_dispatch() -> Result<()> {
        use super::{get_coeffs, init_get_coeffs, select_get_coeffs, GetCoeffsFunc};
        use crate::dec::VP8BandProbas;
        use crate::utils::{vp8_init_bit_reader, VP8BitReader};

        init_get_coeffs();
        let selected = select_get_coeffs();
        verify_true!(
            ptr::fn_addr_eq(selected, get_coeffs::<false> as GetCoeffsFunc)
                || ptr::fn_addr_eq(selected, get_coeffs::<true> as GetCoeffsFunc)
        )?;

        let payload: [u8; 32] = [
            0xfe, 0xff, 0xaa, 0x55, 0xf0, 0x0f, 0xcc, 0x33, 0xef, 0xbe, 0xad, 0xde, 0x91, 0x72,
            0x53, 0x34, 0xff, 0x80, 0x7f, 0x01, 0xc3, 0x3c, 0x69, 0x96, 0x12, 0x48, 0x84, 0x21,
            0xdb, 0xbd, 0x42, 0x24,
        ];
        let dq = [3, 5];
        for prob_fill in [1u8, 32, 128] {
            let band = VP8BandProbas { probas: [[prob_fill; 11]; 3] };
            let prob = [&band; 17];
            let mut br_fast = VP8BitReader::default();
            let mut br_alt = VP8BitReader::default();
            let mut out_fast = [0i16; 16];
            let mut out_alt = [0i16; 16];
            // SAFETY: Both bit readers are initialized over the live 32-byte `payload` array,
            // disjoint from the output buffers and probability table.
            unsafe {
                verify_eq!(vp8_init_bit_reader(&mut br_fast, payload.as_ptr(), payload.len()), 1)?;
                verify_eq!(vp8_init_bit_reader(&mut br_alt, payload.as_ptr(), payload.len()), 1)?;
                let nz_fast = get_coeffs::<false>(&mut br_fast, &prob, 0, &dq, 0, &mut out_fast);
                let nz_alt = get_coeffs::<true>(&mut br_alt, &prob, 0, &dq, 0, &mut out_alt);
                verify_eq!(nz_fast, nz_alt)?;
                verify_eq!(out_fast, out_alt)?;
                if prob_fill == 1 {
                    verify_gt!(nz_fast, 0)?;
                }
                verify_eq!(
                    get_coeffs::<false>(&mut br_fast, &prob, 0, &dq, 16, &mut out_fast),
                    16
                )?;
            }
        }
        Ok(())
    }
}
