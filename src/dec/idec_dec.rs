// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Incremental decoding

use crate::dec::alphai_dec::ALPHDecoder;
use crate::dec::vp8_dec::VP8Io;
use crate::dec::vp8_dec_impl::decode_mb_with_wht;
use crate::dec::vp8i_dec::{VP8Decoder, VP8MB};
use crate::dec::{
    vp8_delete, vp8_enter_critical, vp8_exit_critical, vp8_get_headers, vp8_get_info,
    vp8_get_thread_method, vp8_init_dithering, vp8_init_frame, vp8_init_io, vp8_init_scanline,
    vp8_new, vp8_parse_intra_mode_row, vp8_process_row, vp8l_decode_header, vp8l_decode_image,
    webp_allocate_dec_buffer, webp_avoid_slow_memory, webp_copy_dec_buffer_pixels,
    webp_flip_buffer, webp_init_custom_io, webp_parse_headers, webp_reset_dec_params, VP8IoPutHook,
    VP8IoSetupHook, VP8IoTeardownHook, VP8LDecoder, VP8LDelete, VP8LNew, WebPDecParams,
    WebPFreeDecBuffer, WebPGetFeaturesInternal, WebPHeaderStructure,
};
use crate::dsp::vp8_dec_dsp;
use crate::utils::{
    vp8_bit_reader_set_buffer, vp8_remap_bit_reader, vp8l_bit_reader_set_buffer, webp_safe_calloc,
    webp_safe_free, webp_safe_malloc, VP8BitReader, WebPGetWorkerInterface,
};
use crate::webp::decode::{
    webp_init_dec_buffer, VP8StatusCode, WebPBitstreamFeatures, WebPDecBuffer, WebPDecoderConfig,
    WebpCspMode, WEBP_DECODER_ABI_VERSION,
};
use crate::webp::format_constants::{
    ALPHA_HEADER_LEN, ALPHA_LOSSLESS_COMPRESSION, MAX_CHUNK_PAYLOAD, VP8_FRAME_HEADER_SIZE,
};
use libc::{c_int, c_void, memcpy, memset, ptrdiff_t, size_t};
use std::mem::MaybeUninit;
use std::ptr;

/// In append mode, buffer allocations increase as multiples of this value.
/// Needs to be a power of 2.
const CHUNK_SIZE: usize = 4096;
const MAX_MB_SIZE: usize = 4096;

//------------------------------------------------------------------------------
// Data structures for memory and states

/// Decoding states. State normally flows as:
/// WebpHeader->Vp8Header->Vp8Parts0->Vp8Data->Done for a lossy image, and
/// WebpHeader->Vp8lHeader->Vp8lData->Done for a lossless image.
/// If there is any error the decoder goes into state ERROR.
#[repr(C)]
#[derive(Debug, PartialEq, PartialOrd, Clone, Copy)]
pub enum DecState {
    /// All the data before that of the VP8/VP8L chunk.
    StateWebpHeader,
    /// The VP8 Frame header (within the VP8 chunk).
    StateVp8Header,
    StateVp8Parts0,
    StateVp8Data,
    StateVp8lHeader,
    StateVp8lData,
    StateDone,
    StateError,
}

/// Operating state for the MemBuffer
#[repr(C)]
#[derive(PartialEq, Clone, Copy)]
pub enum MemBufferMode {
    MemModeNone = 0,
    MemModeAppend,
    MemModeMap,
}

/// storage for partition #0 and partial data (in a rolling fashion)
#[repr(C)]
pub struct MemBuffer {
    /// Operation mode
    pub mode: MemBufferMode,
    /// start location of the data to be decoded
    pub start: size_t,
    /// end location
    pub end: size_t,
    /// size of the allocated buffer
    pub buf_size: size_t,
    /// We don't own this buffer in case WebPIUpdate()
    pub buf: *mut u8,

    /// size of partition #0
    pub part0_size: size_t,
    /// buffer to store partition #0
    pub part0_buf: *const u8,
}

#[repr(C)]
pub struct WebPIDecoder {
    /// current decoding state
    pub state: DecState,
    /// Params to store output info
    pub params: WebPDecParams,
    /// for down-casting 'dec'.
    pub is_lossless: bool,
    /// either a VP8Decoder or a VP8LDecoder instance
    pub dec: *mut c_void,
    pub io: VP8Io,

    /// input memory buffer.
    pub mem: MemBuffer,
    /// output buffer (when no external one is supplied,
    /// or if the external one has slow-memory)
    pub output: WebPDecBuffer,
    /// Slow-memory output to copy to eventually.
    pub final_output: *mut WebPDecBuffer,
    /// Compressed VP8/VP8L size extracted from Header.
    pub chunk_size: size_t,

    /// last row reached for intra-mode decoding
    pub last_mb_y: c_int,
}

/// MB context to restore in case vp8_decode_mb() fails
struct MBContext {
    left: VP8MB,
    info: VP8MB,
    token_br: VP8BitReader,
}

//------------------------------------------------------------------------------
// MemBuffer: incoming data handling

#[inline(always)]
fn mem_data_size(mem: &MemBuffer) -> size_t {
    mem.end - mem.start
}

/// Check if we need to preserve the compressed alpha data, as it may not have
/// been decoded yet.
///
/// # Safety
///
/// The caller must ensure that when `idec.state != DecState::StateWebpHeader` and
/// `!idec.is_lossless`, `idec.dec` is non-null, properly aligned for `VP8Decoder`,
/// dereferenceable for reads of `size_of::<VP8Decoder>()` initialized bytes within a single live
/// allocation, and not concurrently mutated for the duration of this call.
unsafe fn need_compressed_alpha(idec: &WebPIDecoder) -> bool {
    if idec.state == DecState::StateWebpHeader {
        // We haven't parsed the headers yet, so we don't know whether the image is
        // lossy or lossless. This also means that we haven't parsed the ALPH chunk.
        return false;
    }
    if idec.is_lossless {
        return false; // ALPH chunk is not present for lossless images.
    }
    let dec = idec.dec as *const VP8Decoder;
    // Must be true as idec.state != StateWebpHeader.
    debug_assert!(!dec.is_null());
    // SAFETY: The caller guarantees that when `idec.state != DecState::StateWebpHeader` and
    // `!idec.is_lossless`, `idec.dec` is non-null, properly aligned, and dereferenceable for
    // reads of an initialized `VP8Decoder` without concurrent mutation.
    unsafe { !(*dec).alpha_data.is_null() && !(*dec).is_alpha_decoded }
}

unsafe fn do_remap(idec: *mut WebPIDecoder, offset: ptrdiff_t) {
    let mem = unsafe { &mut (*idec).mem };
    let new_base = unsafe { mem.buf.add(mem.start) };
    // note: for VP8, setting up idec.io is only really needed at the beginning
    // of the decoding, till partition #0 is complete.
    unsafe {
        (*idec).io.data = new_base;
        (*idec).io.data_size = mem_data_size(mem);
    }

    if !unsafe { (*idec).dec.is_null() } {
        if !unsafe { (*idec).is_lossless } {
            let dec = unsafe { (*idec).dec } as *mut VP8Decoder;
            // SAFETY: Caller guarantees `dec` is a valid, initialized `VP8Decoder`.
            let last_part = unsafe { (*dec).num_parts_minus_one };
            if offset != 0 {
                for p in 0..=last_part {
                    // SAFETY: `p <= last_part` is within `(*dec).parts`, and `offset` shifts into
                    // the remapped input buffer.
                    unsafe { vp8_remap_bit_reader(&raw mut (*dec).parts[p as usize], offset) };
                }
                // Remap partition #0 data pointer to new offset, but only in MAP
                // mode (in APPEND mode, partition #0 is copied into a fixed memory).
                if mem.mode == MemBufferMode::MemModeMap {
                    // SAFETY: `(*dec).br` points into the mapped input buffer being shifted by
                    // `offset`.
                    unsafe { vp8_remap_bit_reader(&raw mut (*dec).br, offset) };
                }
            }
            // SAFETY: `last_part` is within `(*dec).parts` on the initialized `VP8Decoder`.
            let last_start = unsafe { (*dec).parts[last_part as usize].buf };
            // 'last_start' will be NULL when 'idec->state' is < STATE_VP8_PARTS0
            // and through a portion of that state (when there isn't enough data to
            // parse the partitions). The bitreader is only used meaningfully when
            // there is enough data to begin parsing partition 0.
            if !last_start.is_null() {
                // SAFETY: `last_start` lies within `mem.buf[..mem.end]` after remapping, and
                // `(*dec).parts[last_part]` is a valid bit reader.
                unsafe {
                    vp8_bit_reader_set_buffer(
                        &raw mut (*dec).parts[last_part as usize],
                        last_start,
                        mem.buf.add(mem.end).offset_from(last_start) as size_t,
                    );
                }
            }
            // SAFETY: The caller of `do_remap` guarantees `idec` is non-null, aligned,
            // dereferenceable for reads of an initialized `WebPIDecoder` with no live `&mut`
            // aliases (`mem` is no longer used), and `dec` is a valid `VP8Decoder`.
            if unsafe { need_compressed_alpha(&*idec) } {
                // SAFETY: `dec` is a valid `VP8Decoder` and `alpha_data` lies in the remapped
                // buffer so offsetting by `offset` stays within the new allocation.
                let alph_dec = unsafe {
                    (*dec).alpha_data = (*dec).alpha_data.offset(offset);
                    (*dec).alph_dec
                };
                if !alph_dec.is_null() && !unsafe { (*alph_dec).vp8l_dec.is_null() } {
                    // SAFETY: `alph_dec` is non-null and initialized.
                    if unsafe { (*alph_dec).method } == ALPHA_LOSSLESS_COMPRESSION as i32 {
                        // SAFETY: `(*alph_dec).vp8l_dec` was checked non-null above and
                        // `(*dec).alpha_data` holds at least `(*dec).alpha_data_size` bytes.
                        let (alph_vp8l_dec, alpha_data, alpha_data_size) = unsafe {
                            ((*alph_dec).vp8l_dec, (*dec).alpha_data, (*dec).alpha_data_size)
                        };
                        debug_assert!(alpha_data_size >= ALPHA_HEADER_LEN as size_t);
                        // SAFETY: `alpha_data` has at least `alpha_data_size >= ALPHA_HEADER_LEN`
                        // readable bytes and `alph_vp8l_dec` is a valid `VP8LDecoder`.
                        unsafe {
                            vp8l_bit_reader_set_buffer(
                                &mut (*alph_vp8l_dec).br,
                                alpha_data.add(ALPHA_HEADER_LEN as usize),
                                alpha_data_size - ALPHA_HEADER_LEN as size_t,
                            );
                        }
                    } else {
                        // alph_dec->method == ALPHA_NO_COMPRESSION
                        // Nothing special to do in this case.
                    }
                }
            }
        } else {
            // Resize lossless bitreader
            let dec = unsafe { (*idec).dec } as *mut VP8LDecoder;
            unsafe {
                vp8l_bit_reader_set_buffer(&mut (*dec).br, new_base, mem_data_size(mem));
            }
        }
    }
}

/// Appends data to the end of MemBuffer->buf. It expands the allocated memory
/// size if required and also updates VP8BitReader's if new memory is allocated.
#[must_use]
unsafe fn append_to_mem_buffer(
    idec: *mut WebPIDecoder,
    data: *const u8,
    data_size: size_t,
) -> bool {
    // SAFETY: The caller of `append_to_mem_buffer` guarantees `idec` is non-null, aligned,
    // dereferenceable for reads of an initialized `WebPIDecoder` without aliasing, and `(*idec).dec`
    // is a valid `VP8Decoder` when `state != StateWebpHeader && !is_lossless`.
    let need_compressed_alpha = unsafe { need_compressed_alpha(&*idec) };
    let dec = unsafe { (*idec).dec } as *mut VP8Decoder;
    let mem = unsafe { &mut (*idec).mem };
    let old_start =
        if mem.buf.is_null() { ptr::null_mut() } else { unsafe { mem.buf.add(mem.start) } };
    let old_base: *const u8 =
        if need_compressed_alpha { unsafe { (*dec).alpha_data } } else { old_start };
    debug_assert!(!mem.buf.is_null() || mem.start == 0);
    debug_assert!(mem.mode == MemBufferMode::MemModeAppend);
    if data_size > MAX_CHUNK_PAYLOAD as size_t {
        // security safeguard: trying to allocate more than what the format
        // allows for a chunk should be considered a smoke smell.
        return false;
    }

    // Need some free memory
    if mem.end + data_size > mem.buf_size {
        // TODO: b/425837989 - old_base can be null. Consider checking that in phase 2.
        let new_mem_start = unsafe { old_start.offset_from(old_base) as usize };
        let current_size = mem_data_size(mem) + new_mem_start;
        let new_size = current_size as u64 + data_size as u64;
        let extra_size = (new_size + CHUNK_SIZE as u64 - 1) & !(CHUNK_SIZE as u64 - 1);
        let new_buf = webp_safe_malloc(extra_size, std::mem::size_of::<u8>()) as *mut u8;
        if new_buf.is_null() {
            return false;
        }
        if !old_base.is_null() {
            unsafe {
                memcpy(new_buf as *mut c_void, old_base as *const c_void, current_size);
            }
        }
        webp_safe_free(mem.buf as *mut c_void);
        mem.buf = new_buf;
        mem.buf_size = extra_size as size_t;
        mem.start = new_mem_start;
        mem.end = current_size;
    }

    debug_assert!(!mem.buf.is_null());
    unsafe {
        memcpy(mem.buf.add(mem.end) as *mut c_void, data as *const c_void, data_size);
    }
    mem.end += data_size;
    debug_assert!(mem.end <= mem.buf_size);

    // TODO: b/425837989 - old_start can be null. Consider checking that in phase 2.
    let offset = (unsafe { mem.buf.add(mem.start) } as isize) - (old_start as isize);
    unsafe { do_remap(idec, offset) };
    true
}

#[must_use]
unsafe fn remap_mem_buffer(idec: *mut WebPIDecoder, data: *const u8, data_size: size_t) -> bool {
    let mem = unsafe { &mut (*idec).mem };
    let old_buf = mem.buf;
    let old_start =
        if old_buf.is_null() { ptr::null_mut() } else { unsafe { old_buf.add(mem.start) } };
    debug_assert!(!old_buf.is_null() || mem.start == 0);
    debug_assert!(mem.mode == MemBufferMode::MemModeMap);

    if data_size < mem.buf_size {
        return false; // can't remap to a shorter buffer!
    }

    mem.buf = data as *mut u8;
    mem.end = data_size;
    mem.buf_size = data_size;

    // TODO: b/425837989 - old_start can be null. Consider checking that in phase 2.
    let offset = (unsafe { mem.buf.add(mem.start) } as isize) - (old_start as isize);
    unsafe { do_remap(idec, offset) };
    true
}

fn init_mem_buffer(mem: &mut MemBuffer) {
    mem.mode = MemBufferMode::MemModeNone;
    mem.buf = ptr::null_mut();
    mem.buf_size = 0;
    mem.part0_buf = ptr::null();
    mem.part0_size = 0;
}

fn clear_mem_buffer(mem: &mut MemBuffer) {
    if mem.mode == MemBufferMode::MemModeAppend {
        webp_safe_free(mem.buf as *mut c_void);
        webp_safe_free(mem.part0_buf as *mut c_void);
    }
}

#[must_use]
fn check_mem_buffer_mode(mem: &mut MemBuffer, expected: MemBufferMode) -> bool {
    if mem.mode == MemBufferMode::MemModeNone {
        mem.mode = expected; // switch to the expected mode
    } else if mem.mode != expected {
        return false; // we mixed the modes => error
    }
    debug_assert!(mem.mode == expected); // mode is ok
    true
}

/// Transitions `idec` into `DecState::StateError`, tearing down any active lossy
/// decoding state, and returns `error`.
///
/// # Safety
///
/// The caller must ensure that:
/// - `idec` is non-null, properly aligned for `WebPIDecoder`, and dereferenceable for reads and
///   writes of `(*idec).state` (and `(*idec).dec` and `(*idec).io` when
///   `(*idec).state == DecState::StateVp8Data`) within a single live allocation, with no live
///   Rust references aliasing `*idec` or its accessed fields.
/// - When `(*idec).state == DecState::StateVp8Data`, `(*idec).dec` is non-null, properly aligned
///   for `VP8Decoder`, and points to an initialized `VP8Decoder` paired with `(*idec).io` for
///   which `vp8_enter_critical` succeeded and `vp8_exit_critical` is safe to invoke (including
///   when `vp8_exit_critical` has already run before `finish_decoding`), with no aliasing
///   references to `*(*idec).dec`.
unsafe fn idec_error(idec: *mut WebPIDecoder, error: VP8StatusCode) -> VP8StatusCode {
    // SAFETY: The caller guarantees `idec` is non-null, properly aligned, and dereferenceable
    // for reads and writes of `state` (and `dec`/`io` when `state == StateVp8Data`) with no
    // aliasing references, and that `(*idec).dec` is a valid initialized `VP8Decoder` paired with
    // `(*idec).io` for which `vp8_exit_critical` is safe to invoke when
    // `(*idec).state == StateVp8Data`.
    unsafe {
        if (*idec).state == DecState::StateVp8Data {
            // Synchronize the thread, clean-up and check for errors.
            vp8_exit_critical((*idec).dec as *mut VP8Decoder, &raw mut (*idec).io);
        }
        (*idec).state = DecState::StateError;
    }
    error
}

/// Marks decoding as done, applies the optional vertical flip, and copies
/// into the caller-provided final output buffer if one was set. Must be
/// called last.
#[must_use]
unsafe fn finish_decoding(idec: *mut WebPIDecoder) -> VP8StatusCode {
    // SAFETY: Caller guarantees `idec` is a valid, aligned, initialized `WebPIDecoder`.
    let (options, output) = unsafe { ((*idec).params.options, (*idec).params.output) };

    if !options.is_null() && unsafe { (*options).flip != 0 } {
        // SAFETY: `output` is the initialized `WebPDecBuffer` configured in `(*idec).params`.
        let status = unsafe { webp_flip_buffer(output) };
        if status as u32 != VP8StatusCode::Vp8StatusOk as u32 {
            // SAFETY: The caller of `finish_decoding` guarantees `idec` is a valid, aligned
            // `WebPIDecoder` with no aliasing references; on the lossy path (`StateVp8Data`),
            // `vp8_enter_critical` succeeded on `(*idec).dec` and `vp8_exit_critical` (which
            // already ran in `decode_remaining`) is safe to invoke again.
            return unsafe { idec_error(idec, status) };
        }
    }
    // SAFETY: `idec` is valid and initialized.
    let final_output = unsafe { (*idec).final_output };
    if !final_output.is_null() {
        // Do the slow-copy.
        // SAFETY: `output` and `final_output` are valid initialized `WebPDecBuffer`s.
        let status = unsafe { webp_copy_dec_buffer_pixels(output, final_output) };
        // SAFETY: `(*idec).output` is owned by `idec` and valid to free.
        unsafe { WebPFreeDecBuffer(&raw mut (*idec).output) };
        if status as u32 != VP8StatusCode::Vp8StatusOk as u32 {
            // SAFETY: Same as above: `idec` is valid and aligned with no aliasing references,
            // and on the lossy path `vp8_exit_critical` is safe to invoke again.
            return unsafe { idec_error(idec, status) };
        }
        debug_assert!(unsafe { (*final_output).is_external_memory >= 2 });
        // SAFETY: `final_output` is a valid slow external buffer and `output` points to
        // `(*idec).output`, which was freed above.
        unsafe {
            *output = (*final_output).borrowed_copy();
            (*idec).final_output = ptr::null_mut();
        }
    }
    // SAFETY: `idec` is valid and aligned for writes to `state`.
    unsafe { (*idec).state = DecState::StateDone };
    VP8StatusCode::Vp8StatusOk
}

//------------------------------------------------------------------------------
// Macroblock-decoding contexts

fn save_context(left: &VP8MB, info: &VP8MB, token_br: &VP8BitReader, context: &mut MBContext) {
    context.left = left.clone();
    context.info = info.clone();
    context.token_br = token_br.clone();
}

fn restore_context(
    context: &MBContext,
    left: &mut VP8MB,
    info: &mut VP8MB,
    token_br: &mut VP8BitReader,
) {
    *left = context.left.clone();
    *info = context.info.clone();
    *token_br = context.token_br.clone();
}

//------------------------------------------------------------------------------

unsafe fn change_state(idec: *mut WebPIDecoder, new_state: DecState, consumed_bytes: size_t) {
    unsafe {
        let mem = &mut (*idec).mem;
        (*idec).state = new_state;
        mem.start += consumed_bytes;
        debug_assert!(mem.start <= mem.end);
        (*idec).io.data = mem.buf.add(mem.start);
        (*idec).io.data_size = mem_data_size(mem);
    }
}

/// Headers
///
/// # Safety
///
/// `idec` must be non-null, aligned, initialized, and exclusively accessible for
/// the call. When `(*idec).mem.buf` is non-null, `mem.start..mem.end` must lie
/// within a single live allocation of initialized bytes not concurrently mutated
/// during this call.
unsafe fn decode_web_pheaders(idec: *mut WebPIDecoder) -> VP8StatusCode {
    // SAFETY: Caller guarantees `idec` is non-null, aligned, and initialized per `# Safety`.
    let (mem_buf, mem_start, curr_size) = unsafe {
        let mem = &(*idec).mem;
        (mem.buf, mem.start, mem_data_size(mem))
    };
    if mem_buf.is_null() {
        return VP8StatusCode::Vp8StatusSuspended;
    }
    if curr_size > isize::MAX as usize {
        // SAFETY: The caller of `decode_web_pheaders` guarantees `idec` is valid and aligned
        // in `StateWebpHeader` with no aliasing references.
        return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusInvalidParam) };
    }
    // SAFETY: `mem_buf` is non-null and `mem_start..mem_end` lies within a single live allocation.
    let data = unsafe { mem_buf.add(mem_start) };
    let (offset, alpha_range, compressed_size, is_lossless) = {
        let input = if curr_size == 0 {
            &[]
        } else {
            // SAFETY: `mem_buf` is non-null and `mem_start..mem_end` spans
            // `curr_size <= isize::MAX` initialized readable bytes in one
            // allocation with no concurrent mutation per `# Safety`.
            unsafe { std::slice::from_raw_parts(data, curr_size) }
        };
        let mut headers = WebPHeaderStructure { data: input, ..Default::default() };
        // SAFETY: `headers` is a valid initialized `WebPHeaderStructure` over the readable slice
        // `input`.
        let status = unsafe { webp_parse_headers(&mut headers) };
        if status == VP8StatusCode::Vp8StatusNotEnoughData {
            return VP8StatusCode::Vp8StatusSuspended; // We haven't found a VP8 chunk yet.
        } else if status as u32 != VP8StatusCode::Vp8StatusOk as u32 {
            // SAFETY: The caller of `decode_web_pheaders` guarantees `idec` is valid and aligned
            // in `StateWebpHeader` with no aliasing references.
            return unsafe { idec_error(idec, status) };
        }
        (headers.offset, headers.alpha_range, headers.compressed_size, headers.is_lossless)
    };

    // SAFETY: `idec` is valid and aligned for writes to `chunk_size` and `is_lossless`.
    unsafe {
        (*idec).chunk_size = compressed_size;
        (*idec).is_lossless = is_lossless;
    }
    if !is_lossless {
        // SAFETY: `vp8_new` allocates and initializes a new `VP8Decoder`.
        let dec = unsafe { vp8_new() };
        if dec.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        let (alpha_data, alpha_data_size) = match alpha_range {
            Some(range) => {
                // SAFETY: `webp_parse_headers` returned `Vp8StatusOk`, ensuring
                // `range.start <= range.end <= curr_size` within `data`.
                (unsafe { data.add(range.start) }.cast_const(), range.len())
            }
            None => (ptr::null(), 0),
        };
        // SAFETY: `dec` was just allocated non-null by `vp8_new`, and `idec` is valid.
        unsafe {
            (*dec).incremental = true;
            (*dec).alpha_data = alpha_data;
            (*dec).alpha_data_size = alpha_data_size;
            (*idec).dec = dec as *mut c_void;
        }
        // SAFETY: `idec` is valid and `offset <= curr_size`.
        unsafe { change_state(idec, DecState::StateVp8Header, offset) };
    } else {
        // SAFETY: `VP8LNew` allocates and initializes a new `VP8LDecoder`.
        let dec = unsafe { VP8LNew() };
        if dec.is_null() {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        // SAFETY: `idec` is valid for writes to `dec` and `offset <= curr_size`.
        unsafe {
            (*idec).dec = dec as *mut c_void;
            change_state(idec, DecState::StateVp8lHeader, offset);
        }
    }
    VP8StatusCode::Vp8StatusOk
}

unsafe fn decode_vp8_frame_header(idec: *mut WebPIDecoder) -> VP8StatusCode {
    // SAFETY: Caller guarantees `idec` is valid and `mem.start <= mem.end` within `mem.buf`.
    let (data, curr_size, chunk_size) = unsafe {
        let mem = &(*idec).mem;
        (mem.buf.add(mem.start), mem_data_size(mem), (*idec).chunk_size)
    };
    let mut width: c_int = 0;
    let mut height: c_int = 0;

    if curr_size < VP8_FRAME_HEADER_SIZE as size_t {
        // Not enough data bytes to extract VP8 Frame Header.
        return VP8StatusCode::Vp8StatusSuspended;
    }
    // SAFETY: `data` has `curr_size` readable bytes and `width`/`height` are local out-pointers.
    if unsafe { vp8_get_info(data, curr_size, chunk_size, &mut width, &mut height) } == 0 {
        // SAFETY: The caller of `decode_vp8_frame_header` guarantees `idec` is valid and
        // aligned in `StateVp8Header` with no aliasing references.
        return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusBitstreamError) };
    }

    // SAFETY: `curr_size >= VP8_FRAME_HEADER_SIZE` (>= 3) was checked above.
    let bits = unsafe {
        (*data.add(0)) as u32 | ((*data.add(1) as u32) << 8) | ((*data.add(2) as u32) << 16)
    };
    // SAFETY: `idec` is valid and aligned for writes to `mem.part0_size`, `io`, and `state`.
    unsafe {
        (*idec).mem.part0_size = (bits >> 5) as size_t + VP8_FRAME_HEADER_SIZE as size_t;
        (*idec).io.data = data;
        (*idec).io.data_size = curr_size;
        (*idec).state = DecState::StateVp8Parts0;
    }
    VP8StatusCode::Vp8StatusOk
}

/// Partition #0
unsafe fn copy_parts0_data(idec: *mut WebPIDecoder) -> VP8StatusCode {
    unsafe {
        let dec = &mut *((*idec).dec as *mut VP8Decoder);
        let br = &mut dec.br;
        let part_size = br.buf_end.offset_from(br.buf) as size_t;
        let mem = &mut (*idec).mem;
        debug_assert!(!(*idec).is_lossless);
        debug_assert!(mem.part0_buf.is_null());
        // the following is a format limitation, no need for runtime check:
        debug_assert!(part_size <= mem.part0_size);
        // can't have zero-size partition #0
        if part_size == 0 {
            return VP8StatusCode::Vp8StatusBitstreamError;
        }
        if mem.mode == MemBufferMode::MemModeAppend {
            // We copy and grab ownership of the partition #0 data.
            let part0_buf = webp_safe_malloc(1, part_size) as *mut u8;
            if part0_buf.is_null() {
                return VP8StatusCode::Vp8StatusOutOfMemory;
            }
            memcpy(part0_buf as *mut c_void, br.buf as *const c_void, part_size);
            mem.part0_buf = part0_buf;
            vp8_bit_reader_set_buffer(br, part0_buf, part_size);
        } else {
            // Else: just keep pointers to the partition #0's data in dec->br.
        }
        mem.start += part_size;
        VP8StatusCode::Vp8StatusOk
    }
}

unsafe fn decode_partition0(idec: *mut WebPIDecoder) -> VP8StatusCode {
    // SAFETY: Caller guarantees `idec` is a valid, aligned, initialized lossy `WebPIDecoder`.
    let (dec, io, options, output) = unsafe {
        (
            (*idec).dec as *mut VP8Decoder,
            &raw mut (*idec).io,
            (*idec).params.options,
            (*idec).params.output,
        )
    };

    // Wait till we have enough data for the whole partition #0
    // SAFETY: `idec` is valid and initialized.
    if unsafe { mem_data_size(&(*idec).mem) < (*idec).mem.part0_size } {
        return VP8StatusCode::Vp8StatusSuspended;
    }

    // SAFETY: `dec` and `io` are valid initialized `VP8Decoder` and `VP8Io` pointers.
    if unsafe { vp8_get_headers(dec, io) } == 0 {
        // SAFETY: `dec` is a valid `VP8Decoder`.
        let status = unsafe { (*dec).status };
        if status == VP8StatusCode::Vp8StatusSuspended
            || status as u32 == VP8StatusCode::Vp8StatusNotEnoughData as u32
        {
            // treating NOT_ENOUGH_DATA as SUSPENDED state
            return VP8StatusCode::Vp8StatusSuspended;
        }
        // SAFETY: The caller of `decode_partition0` guarantees `idec` is valid and aligned
        // in `StateVp8Parts0` with no aliasing references.
        return unsafe { idec_error(idec, status) };
    }

    // Allocate/Verify output buffer now
    // SAFETY: `io`, `options`, and `output` are valid pointers from `idec`.
    let status = unsafe { webp_allocate_dec_buffer((*io).width, (*io).height, options, output) };
    // SAFETY: `dec` is a valid `VP8Decoder`.
    unsafe { (*dec).status = status };
    if status as u32 != VP8StatusCode::Vp8StatusOk as u32 {
        // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Parts0`.
        return unsafe { idec_error(idec, status) };
    }
    // This change must be done before calling vp8_init_frame()
    // SAFETY: `dec`, `io`, and `options` are valid initialized pointers.
    unsafe {
        (*dec).mt_method = vp8_get_thread_method(options, ptr::null(), (*io).width, (*io).height);
        vp8_init_dithering(options, dec);
    }

    // SAFETY: `idec` is a valid lossy `WebPIDecoder` with partition #0 parsed.
    let status = unsafe { copy_parts0_data(idec) };
    // SAFETY: `dec` is a valid `VP8Decoder`.
    unsafe { (*dec).status = status };
    if status as u32 != VP8StatusCode::Vp8StatusOk as u32 {
        // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Parts0`.
        return unsafe { idec_error(idec, status) };
    }

    // Finish setting up the decoding parameters. Will call io->setup().
    // SAFETY: `dec` and `io` are valid initialized pointers ready to enter the critical section.
    if unsafe { vp8_enter_critical(dec, io) } as u32 != VP8StatusCode::Vp8StatusOk as u32 {
        // SAFETY: `idec` and `dec` are valid initialized pointers.
        let status = unsafe {
            if (*idec).params.status != VP8StatusCode::Vp8StatusOk {
                (*idec).params.status
            } else {
                (*dec).status
            }
        };
        // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Parts0`.
        return unsafe { idec_error(idec, status) };
    }

    // Note: past this point, teardown() must always be called
    // in case of error.
    // SAFETY: `idec` is valid and aligned for writes to `state`.
    unsafe { (*idec).state = DecState::StateVp8Data };
    // Allocate memory and prepare everything.
    // SAFETY: `dec` and `io` are valid and in an active critical section.
    if unsafe { vp8_init_frame(dec, io) } == 0 {
        // SAFETY: `idec` is valid and aligned with no aliasing references, and
        // `vp8_enter_critical(dec, io)` succeeded above so `(*idec).dec` is in an active
        // critical section paired with `(*idec).io`.
        return unsafe { idec_error(idec, (*dec).status) };
    }
    VP8StatusCode::Vp8StatusOk
}

/// Remaining partitions
unsafe fn decode_remaining(idec: *mut WebPIDecoder) -> VP8StatusCode {
    let dec = unsafe { (*idec).dec } as *mut VP8Decoder;
    let io = unsafe { &raw mut (*idec).io };

    // Make sure partition #0 has been read before, to set dec to ready.
    if !unsafe { (*dec).ready } {
        // SAFETY: The caller of `decode_remaining` guarantees `idec` is valid and aligned in
        // `StateVp8Data` with an active `VP8Decoder` critical section and no aliasing references.
        return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusBitstreamError) };
    }
    let transform_wht = vp8_dec_dsp().transform_wht;
    // Like ParseFrame() in vp8_dec.c, stop at the last macroblock row needed by
    // the crop window: the rows below are never emitted.
    while unsafe { (*dec).mb_y < (*dec).br_mb_y } {
        if unsafe { (*idec).last_mb_y != (*dec).mb_y } {
            if unsafe { vp8_parse_intra_mode_row(&raw mut (*dec).br, dec) } == 0 {
                // note: normally, error shouldn't occur since we already have the whole
                // partition0 available here in DecodeRemaining(). Reaching EOF while
                // reading intra modes really means a BITSTREAM_ERROR.
                // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Data` with an
                // active `VP8Decoder` critical section and no live references to `*idec`/`*dec`.
                return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusBitstreamError) };
            }
            unsafe { (*idec).last_mb_y = (*dec).mb_y };
        }
        while unsafe { (*dec).mb_x < (*dec).mb_w } {
            // SAFETY: `dec` is initialized for incremental decoding (`(*dec).ready` checked
            // above); `mb_y`, `num_parts_minus_one`, and `parts` are main-thread-owned fields
            // not concurrently accessed by the worker, and `num_parts_minus_one < MAX_NUM_PARTITIONS`.
            let token_br: *mut VP8BitReader = unsafe {
                &raw mut (*dec).parts[((*dec).mb_y as u32 & (*dec).num_parts_minus_one) as usize]
            };
            let mut context = unsafe { MaybeUninit::<MBContext>::zeroed().assume_init() };
            // SAFETY: `mb_info` and `mb_x` (`0 <= mb_x < mb_w`) are main-thread-owned fields
            // initialized by `vp8_init_frame`; `mb_info.offset(-1)` and `mb_info.offset(mb_x)`
            // point to valid, initialized `VP8MB` entries, and `token_br` points to a valid,
            // initialized `VP8BitReader` in `(*dec).parts`. Reading only these fields avoids
            // forming `&*dec` over worker-mutated fields (e.g., `dithering_rg`, `status`,
            // `error_msg`, `ready`, `thread_ctx`, and the alpha state).
            unsafe {
                let mb_info = (*dec).mb_info;
                let mb_x = (*dec).mb_x;
                debug_assert!(mb_x >= 0);
                save_context(
                    &*mb_info.offset(-1),
                    &*mb_info.offset(mb_x as isize),
                    &*token_br,
                    &mut context,
                );
            }

            // SAFETY:
            // - `dec` is valid and initialized for incremental decoding (`(*dec).ready` checked
            //   above, `(*dec).mb_x < (*dec).mb_w`, and `vp8_init_frame`/`vp8_parse_intra_mode_row`
            //   have initialized `mb_info`, `mb_data`, `f_info`, `proba`, and `dqm`) with
            //   exclusive access to the macroblock state and no live Rust references into `*dec`.
            // - `token_br` points to the main-thread-owned `(*dec).parts[...]` entry, disjoint
            //   from `mb_info`, `mb_data`, `f_info`, `proba`, and `dqm`.
            // - `transform_wht` was hoisted from `vp8_dec_dsp().transform_wht`, which is populated
            //   with a valid WHT kernel safe for a 16-`i16` DC input and 384-`i16` `coeffs` buffer.
            if unsafe { decode_mb_with_wht(dec, token_br, transform_wht) } == 0 {
                // We shouldn't fail when MAX_MB data was available, or when a
                // non-last partition (whose full size is already in memory) runs out.
                if unsafe {
                    ((*dec).mb_y as u32 & (*dec).num_parts_minus_one) != (*dec).num_parts_minus_one
                } || (unsafe { (*dec).num_parts_minus_one } == 0
                    && mem_data_size(unsafe { &(*idec).mem }) > MAX_MB_SIZE)
                {
                    // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Data` with an
                    // active `VP8Decoder` critical section and no live references into `*dec`.
                    return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusBitstreamError) };
                }
                // Synchronize the threads.
                if unsafe { (*dec).mt_method } > 0 {
                    if unsafe {
                        ((*WebPGetWorkerInterface()).sync.expect("Sync hook not set"))(
                            &raw mut (*dec).worker,
                        )
                    } == 0
                    {
                        // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Data` with
                        // an active `VP8Decoder` critical section and no live references into `*dec`.
                        return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusBitstreamError) };
                    }
                }
                // SAFETY: Any active worker was synchronized above; `0 <= mb_x < mb_w`, so
                // `mb_info.offset(-1)` and `mb_info.offset(mb_x)` are distinct, exclusively
                // writable `VP8MB` entries disjoint from `token_br` (`(*dec).parts[...]`).
                unsafe {
                    let mb_info = (*dec).mb_info;
                    let mb_x = (*dec).mb_x;
                    debug_assert!(mb_x >= 0);
                    restore_context(
                        &context,
                        &mut *mb_info.offset(-1),
                        &mut *mb_info.offset(mb_x as isize),
                        &mut *token_br,
                    );
                }
                return VP8StatusCode::Vp8StatusSuspended;
            }
            // Release buffer only if there is only one partition
            if unsafe { (*dec).num_parts_minus_one } == 0 {
                // SAFETY: `token_br` points to the initialized `(*dec).parts[0]` reader whose
                // `buf` lies within the `(*idec).mem.buf..=(*idec).mem.buf + (*idec).mem.end`
                // allocation.
                unsafe {
                    (*idec).mem.start = (*token_br).buf.offset_from((*idec).mem.buf) as size_t;
                    debug_assert!((*idec).mem.start <= (*idec).mem.end);
                }
            }
            unsafe { (*dec).mb_x += 1 };
        }
        unsafe { vp8_init_scanline(dec) }; // Prepare for next scanline

        // Reconstruct, filter and emit the row.
        if unsafe { vp8_process_row(dec, io) } == 0 {
            // SAFETY: Same as above: `idec` is valid and aligned in `StateVp8Data` with an active
            // `VP8Decoder` critical section.
            return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusUserAbort) };
        }
        unsafe { (*dec).mb_y += 1 };
    }
    // Synchronize the thread and check for errors.
    if unsafe { vp8_exit_critical(dec, io) } == 0 {
        // Prevent re-entry in IDecError.
        // SAFETY: `idec` is valid and aligned for writes to `state`.
        unsafe { (*idec).state = DecState::StateError };
        // SAFETY: `idec` is valid and aligned with no aliasing references, and
        // `(*idec).state` is already `StateError` so `vp8_exit_critical` is not re-entered.
        return unsafe { idec_error(idec, VP8StatusCode::Vp8StatusUserAbort) };
    }
    unsafe {
        (*dec).ready = false;
        finish_decoding(idec)
    }
}

unsafe fn error_status_lossless(idec: *mut WebPIDecoder, status: VP8StatusCode) -> VP8StatusCode {
    match status {
        VP8StatusCode::Vp8StatusSuspended | VP8StatusCode::Vp8StatusNotEnoughData => {
            VP8StatusCode::Vp8StatusSuspended
        }
        // SAFETY: The caller of `error_status_lossless` guarantees `idec` is valid and aligned
        // with no aliasing references and `(*idec).state != StateVp8Data`.
        _ => unsafe { idec_error(idec, status) },
    }
}

unsafe fn decode_vp8_lheader(idec: *mut WebPIDecoder) -> VP8StatusCode {
    // SAFETY: Caller guarantees `idec` is a valid, aligned, initialized lossless `WebPIDecoder`.
    let (io, dec, options, output, curr_size, chunk_size) = unsafe {
        debug_assert!((*idec).is_lossless);
        (
            &raw mut (*idec).io,
            (*idec).dec as *mut VP8LDecoder,
            (*idec).params.options,
            (*idec).params.output,
            mem_data_size(&(*idec).mem),
            (*idec).chunk_size,
        )
    };

    // Wait until there's enough data for decoding header.
    if curr_size < (chunk_size >> 3) {
        // SAFETY: `dec` is a valid `VP8LDecoder`.
        unsafe { (*dec).status = VP8StatusCode::Vp8StatusSuspended };
        // SAFETY: `idec` is a valid lossless `WebPIDecoder`.
        return unsafe { error_status_lossless(idec, VP8StatusCode::Vp8StatusSuspended) };
    }

    // SAFETY: `dec` and `io` are valid initialized `VP8LDecoder` and `VP8Io` pointers.
    if unsafe { vp8l_decode_header(dec, io) } == 0 {
        // SAFETY: `dec` is a valid `VP8LDecoder`.
        let status = unsafe {
            if (*dec).status == VP8StatusCode::Vp8StatusBitstreamError && curr_size < chunk_size {
                (*dec).status = VP8StatusCode::Vp8StatusSuspended;
            }
            (*dec).status
        };
        // SAFETY: `idec` is a valid lossless `WebPIDecoder`.
        return unsafe { error_status_lossless(idec, status) };
    }
    // Allocate/verify output buffer now.
    // SAFETY: `io`, `options`, and `output` are valid pointers from `idec`.
    let status = unsafe { webp_allocate_dec_buffer((*io).width, (*io).height, options, output) };
    // SAFETY: `dec` is a valid `VP8LDecoder`.
    unsafe { (*dec).status = status };
    if status as u32 != VP8StatusCode::Vp8StatusOk as u32 {
        // SAFETY: The caller of `decode_vp8_lheader` guarantees `idec` is valid and aligned
        // in `StateVp8lHeader` with no aliasing references.
        return unsafe { idec_error(idec, status) };
    }

    // SAFETY: `idec` is valid and aligned for writes to `state`.
    unsafe { (*idec).state = DecState::StateVp8lData };
    VP8StatusCode::Vp8StatusOk
}

unsafe fn decode_vp8l_data(idec: *mut WebPIDecoder) -> VP8StatusCode {
    unsafe {
        let dec = (*idec).dec as *mut VP8LDecoder;
        let curr_size = mem_data_size(&(*idec).mem);
        debug_assert!((*idec).is_lossless);

        // Switch to incremental decoding if we don't have all the bytes available.
        (*dec).incremental = c_int::from(curr_size < (*idec).chunk_size);

        if vp8l_decode_image(dec) == 0 {
            return error_status_lossless(idec, (*dec).status);
        }
        debug_assert!(
            (*dec).status as u32 == VP8StatusCode::Vp8StatusOk as u32
                || (*dec).status as u32 == VP8StatusCode::Vp8StatusSuspended as u32
        );
        if (*dec).status as u32 == VP8StatusCode::Vp8StatusSuspended as u32 {
            (*dec).status
        } else {
            finish_decoding(idec)
        }
    }
}

/// Main decoding loop
unsafe fn idecode(idec: *mut WebPIDecoder) -> VP8StatusCode {
    unsafe {
        let mut status = if (*idec).state == DecState::StateWebpHeader {
            decode_web_pheaders(idec)
        } else if (*idec).dec.is_null() {
            return VP8StatusCode::Vp8StatusSuspended; // can't continue if we have no decoder.
        } else {
            VP8StatusCode::Vp8StatusSuspended
        };
        if (*idec).state == DecState::StateVp8Header {
            status = decode_vp8_frame_header(idec);
        }
        if (*idec).state == DecState::StateVp8Parts0 {
            status = decode_partition0(idec);
        }
        if (*idec).state == DecState::StateVp8Data {
            let dec = (*idec).dec as *mut VP8Decoder;
            if dec.is_null() {
                return VP8StatusCode::Vp8StatusSuspended; // can't continue if we have no decoder.
            }
            status = decode_remaining(idec);
        }
        if (*idec).state == DecState::StateVp8lHeader {
            status = decode_vp8_lheader(idec);
        }
        if (*idec).state == DecState::StateVp8lData {
            status = decode_vp8l_data(idec);
        }
        status
    }
}

//------------------------------------------------------------------------------
// Internal constructor

#[must_use]
fn new_decoder(
    output_buffer: *mut WebPDecBuffer,
    features: *const WebPBitstreamFeatures,
) -> *mut WebPIDecoder {
    let idec_ptr = webp_safe_calloc(1, std::mem::size_of::<WebPIDecoder>()) as *mut WebPIDecoder;
    if idec_ptr.is_null() {
        return ptr::null_mut();
    }

    unsafe {
        (*idec_ptr).state = DecState::StateWebpHeader;
        (*idec_ptr).chunk_size = 0;

        (*idec_ptr).last_mb_y = -1;

        init_mem_buffer(&mut (*idec_ptr).mem);
        // SAFETY: `idec_ptr` is non-null and uniquely owned here, so
        // `&mut (*idec_ptr).output` and `&mut (*idec_ptr).io` are valid, aligned,
        // zero-initialized mutable references.
        if webp_init_dec_buffer(&mut (*idec_ptr).output) == 0
            || vp8_init_io(&mut (*idec_ptr).io) == 0
        {
            webp_safe_free(idec_ptr as *mut c_void);
            return ptr::null_mut();
        }

        // SAFETY: `idec_ptr` is uniquely owned and aligned; pass a raw field
        // pointer so `ptr::write` inside `webp_reset_dec_params` initializes
        // `params` directly without forming an intermediate reference.
        webp_reset_dec_params(&raw mut (*idec_ptr).params);
        if output_buffer.is_null() || webp_avoid_slow_memory(output_buffer, features) != 0 {
            (*idec_ptr).params.output = &raw mut (*idec_ptr).output;
            (*idec_ptr).final_output = output_buffer;
            if !output_buffer.is_null() {
                (*(*idec_ptr).params.output).colorspace = (*output_buffer).colorspace;
            }
        } else {
            (*idec_ptr).params.output = output_buffer;
            (*idec_ptr).final_output = ptr::null_mut();
        }
        webp_init_custom_io(&raw mut (*idec_ptr).params, &raw mut (*idec_ptr).io); // Plug the I/O
                                                                                   // functions.
    }

    idec_ptr
}

//------------------------------------------------------------------------------
// Public functions

/// Creates a new incremental decoder with the supplied buffer parameter.
/// This output_buffer can be passed NULL, in which case a default output buffer
/// is used (with MODE_RGB). Otherwise, an internal reference to 'output_buffer'
/// is kept, which means that the lifespan of 'output_buffer' must be larger than
/// that of the returned WebPIDecoder object.
/// The supplied 'output_buffer' content MUST NOT be changed between calls to
/// WebPIAppend() or WebPIUpdate() unless 'output_buffer.is_external_memory' is
/// not set to 0. In such a case, it is allowed to modify the pointers, size and
/// stride of output_buffer.u.RGBA or output_buffer.u.YUVA, provided they remain
/// within valid bounds.
/// All other fields of WebPDecBuffer MUST remain constant between calls.
/// Returns NULL if the allocation failed.
#[must_use]
#[unsafe(export_name = prefix!(WebPINewDecoder))]
pub unsafe extern "C" fn WebPINewDecoder(output_buffer: *mut WebPDecBuffer) -> *mut WebPIDecoder {
    new_decoder(output_buffer, ptr::null())
}

/// Instantiate a new incremental decoder object with the requested
/// configuration. The bitstream can be passed using 'data' and 'data_size'
/// parameter, in which case the features will be parsed and stored into
/// config->input. Otherwise, 'data' can be NULL and no parsing will occur.
/// Note that 'config' can be NULL too, in which case a default configuration
/// is used. If 'config' is not NULL, it must outlive the WebPIDecoder object
/// as some references to its fields will be used. No internal copy of 'config'
/// is made.
/// The return WebPIDecoder object must always be deleted calling WebPIDelete().
/// Returns NULL in case of error (and config->status will then reflect
/// the error condition, if available).
#[must_use]
#[unsafe(export_name = prefix!(WebPIDecode))]
pub unsafe extern "C" fn WebPIDecode(
    data: *const u8,
    data_size: size_t,
    config: *mut WebPDecoderConfig,
) -> *mut WebPIDecoder {
    let mut tmp_features = MaybeUninit::<WebPBitstreamFeatures>::uninit();
    unsafe {
        memset(
            tmp_features.as_mut_ptr() as *mut c_void,
            0,
            std::mem::size_of::<WebPBitstreamFeatures>(),
        );
    }
    let mut tmp_features = unsafe { tmp_features.assume_init() };
    let features =
        if config.is_null() { &mut tmp_features } else { unsafe { &mut (*config).input } };

    // Parse the bitstream's features, if requested:
    if !data.is_null() && data_size > 0 {
        if unsafe { WebPGetFeaturesInternal(data, data_size, features, WEBP_DECODER_ABI_VERSION) }
            as u32
            != VP8StatusCode::Vp8StatusOk as u32
        {
            return ptr::null_mut();
        }
    }

    // Create an instance of the incremental decoder
    let idec = if !config.is_null() {
        unsafe { new_decoder(&mut (*config).output, features) }
    } else {
        new_decoder(ptr::null_mut(), features)
    };
    if idec.is_null() {
        return ptr::null_mut();
    }
    // Finish initialization
    if !config.is_null() {
        unsafe {
            (*idec).params.options = &(*config).options;
        }
    }
    idec
}

/// Deletes the WebPIDecoder object and associated memory. Must always be called
/// if WebPINewDecoder, WebPINewRGB or WebPINewYUV succeeded.
#[unsafe(export_name = prefix!(WebPIDelete))]
pub unsafe extern "C" fn WebPIDelete(idec: *mut WebPIDecoder) {
    if idec.is_null() {
        return;
    }
    let idec_mut = unsafe { &mut *idec };
    if !idec_mut.dec.is_null() {
        if !idec_mut.is_lossless {
            if idec_mut.state == DecState::StateVp8Data {
                // Synchronize the thread, clean-up and check for errors.
                // TODO(vrabaud) do we care about the return result?
                unsafe {
                    vp8_exit_critical(idec_mut.dec as *mut VP8Decoder, &mut idec_mut.io);
                }
            }
            unsafe {
                vp8_delete(idec_mut.dec as *mut VP8Decoder);
            }
        } else {
            unsafe {
                VP8LDelete(idec_mut.dec as *mut VP8LDecoder);
            }
        }
    }
    clear_mem_buffer(&mut idec_mut.mem);
    unsafe {
        WebPFreeDecBuffer(&mut idec_mut.output);
    }
    webp_safe_free(idec as *mut c_void);
}

//------------------------------------------------------------------------------
// Wrapper toward WebPINewDecoder

/// This function allocates and initializes an incremental-decoder object, which
/// will output the RGB/A samples specified by 'csp' into a preallocated
/// buffer 'output_buffer'. The size of this buffer is at least
/// 'output_buffer_size' and the stride (distance in bytes between two scanlines)
/// is specified by 'output_stride'.
/// Additionally, output_buffer can be passed NULL in which case the output
/// buffer will be allocated automatically when the decoding starts. The
/// colorspace 'csp' is taken into account for allocating this buffer. All other
/// parameters are ignored.
/// Returns NULL if the allocation failed, or if some parameters are invalid.
#[must_use]
#[unsafe(export_name = prefix!(WebPINewRGB))]
pub unsafe extern "C" fn WebPINewRGB(
    csp: WebpCspMode,
    mut output_buffer: *mut u8,
    mut output_buffer_size: size_t,
    mut output_stride: c_int,
) -> *mut WebPIDecoder {
    let is_external_memory = if !output_buffer.is_null() { 1 } else { 0 };

    if csp >= WebpCspMode::MODE_YUV {
        return ptr::null_mut();
    }
    if is_external_memory == 0 {
        // Overwrite parameters to sane values.
        output_buffer = ptr::null_mut();
        output_buffer_size = 0;
        output_stride = 0;
    } else {
        // A buffer was passed. Validate the other params.
        if output_stride == 0 || output_buffer_size == 0 {
            return ptr::null_mut(); // invalid parameter.
        }
    }
    let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
    if idec.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        (*idec).output.colorspace = csp;
        (*idec).output.is_external_memory = is_external_memory;
        (*idec).output.u.rgba.rgba = output_buffer;
        (*idec).output.u.rgba.stride = output_stride;
        (*idec).output.u.rgba.size = output_buffer_size;
    }
    idec
}

/// This function allocates and initializes an incremental-decoder object, which
/// will output the raw luma/chroma samples into a preallocated planes if
/// supplied. The luma plane is specified by its pointer 'luma', its size
/// 'luma_size' and its stride 'luma_stride'. Similarly, the chroma-u plane
/// is specified by the 'u', 'u_size' and 'u_stride' parameters, and the chroma-v
/// plane by 'v' and 'v_size'. And same for the alpha-plane. The 'a' pointer
/// can be pass NULL in case one is not interested in the transparency plane.
/// Conversely, 'luma' can be passed NULL if no preallocated planes are supplied.
/// In this case, the output buffer will be automatically allocated (using
/// MODE_YUVA) when decoding starts. All parameters are then ignored.
/// Returns NULL if the allocation failed or if a parameter is invalid.
#[must_use]
#[unsafe(export_name = prefix!(WebPINewYUVA))]
pub unsafe extern "C" fn WebPINewYUVA(
    mut luma: *mut u8,
    mut luma_size: size_t,
    mut luma_stride: c_int,
    mut u: *mut u8,
    mut u_size: size_t,
    mut u_stride: c_int,
    mut v: *mut u8,
    mut v_size: size_t,
    mut v_stride: c_int,
    mut a: *mut u8,
    mut a_size: size_t,
    mut a_stride: c_int,
) -> *mut WebPIDecoder {
    let is_external_memory = if !luma.is_null() { 1 } else { 0 };
    let colorspace = if is_external_memory == 0 {
        // Overwrite parameters to sane values.
        luma = ptr::null_mut();
        luma_size = 0;
        u = ptr::null_mut();
        u_size = 0;
        v = ptr::null_mut();
        v_size = 0;
        a = ptr::null_mut();
        a_size = 0;
        luma_stride = 0;
        u_stride = 0;
        v_stride = 0;
        a_stride = 0;
        WebpCspMode::MODE_YUVA
    } else {
        // A luma buffer was passed. Validate the other parameters.
        if u.is_null() || v.is_null() {
            return ptr::null_mut();
        }
        if luma_size == 0 || u_size == 0 || v_size == 0 {
            return ptr::null_mut();
        }
        if luma_stride == 0 || u_stride == 0 || v_stride == 0 {
            return ptr::null_mut();
        }
        if !a.is_null() && (a_size == 0 || a_stride == 0) {
            return ptr::null_mut();
        }
        if a.is_null() {
            WebpCspMode::MODE_YUV
        } else {
            WebpCspMode::MODE_YUVA
        }
    };

    let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
    if idec.is_null() {
        return ptr::null_mut();
    }

    unsafe {
        (*idec).output.colorspace = colorspace;
        (*idec).output.is_external_memory = is_external_memory;
        (*idec).output.u.yuva.y = luma;
        (*idec).output.u.yuva.y_stride = luma_stride;
        (*idec).output.u.yuva.y_size = luma_size;
        (*idec).output.u.yuva.u = u;
        (*idec).output.u.yuva.u_stride = u_stride;
        (*idec).output.u.yuva.u_size = u_size;
        (*idec).output.u.yuva.v = v;
        (*idec).output.u.yuva.v_stride = v_stride;
        (*idec).output.u.yuva.v_size = v_size;
        (*idec).output.u.yuva.a = a;
        (*idec).output.u.yuva.a_stride = a_stride;
        (*idec).output.u.yuva.a_size = a_size;
    }
    idec
}

/// Deprecated version of the above (WebPINewYUVA), without the alpha plane.
/// Kept for backward compatibility.
#[must_use]
#[unsafe(export_name = prefix!(WebPINewYUV))]
pub unsafe extern "C" fn WebPINewYUV(
    luma: *mut u8,
    luma_size: size_t,
    luma_stride: c_int,
    u: *mut u8,
    u_size: size_t,
    u_stride: c_int,
    v: *mut u8,
    v_size: size_t,
    v_stride: c_int,
) -> *mut WebPIDecoder {
    unsafe {
        WebPINewYUVA(
            luma,
            luma_size,
            luma_stride,
            u,
            u_size,
            u_stride,
            v,
            v_size,
            v_stride,
            ptr::null_mut(),
            0,
            0,
        )
    }
}

//------------------------------------------------------------------------------

unsafe fn idec_check_status(idec: *const WebPIDecoder) -> VP8StatusCode {
    match unsafe { (*idec).state } {
        DecState::StateError => VP8StatusCode::Vp8StatusBitstreamError,
        DecState::StateDone => VP8StatusCode::Vp8StatusOk,
        _ => VP8StatusCode::Vp8StatusSuspended,
    }
}

/// Copies and decodes the next available data. Returns VP8_STATUS_OK when
/// the image is successfully decoded. Returns VP8_STATUS_SUSPENDED when more
/// data is expected. Returns error in other cases.
#[unsafe(export_name = prefix!(WebPIAppend))]
pub unsafe extern "C" fn WebPIAppend(
    idec: *mut WebPIDecoder,
    data: *const u8,
    data_size: size_t,
) -> VP8StatusCode {
    if idec.is_null() || data.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    unsafe {
        let status = idec_check_status(idec);
        if status as u32 != VP8StatusCode::Vp8StatusSuspended as u32 {
            return status;
        }
        // Check mixed calls between RemapMemBuffer and AppendToMemBuffer.
        if !check_mem_buffer_mode(&mut (*idec).mem, MemBufferMode::MemModeAppend) {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }
        // Append data to memory buffer
        if !append_to_mem_buffer(idec, data, data_size) {
            return VP8StatusCode::Vp8StatusOutOfMemory;
        }
        idecode(idec)
    }
}

/// A variant of the above function (WebPIAppend) to be used when data buffer contains
/// partial data from the beginning. In this case data buffer is not copied
/// to the internal memory.
/// Note that the value of the 'data' pointer can change between calls to
/// WebPIUpdate, for instance when the data buffer is resized to fit larger data.
#[unsafe(export_name = prefix!(WebPIUpdate))]
pub unsafe extern "C" fn WebPIUpdate(
    idec: *mut WebPIDecoder,
    data: *const u8,
    data_size: size_t,
) -> VP8StatusCode {
    if idec.is_null() || data.is_null() {
        return VP8StatusCode::Vp8StatusInvalidParam;
    }
    unsafe {
        let status = idec_check_status(idec);
        if status as u32 != VP8StatusCode::Vp8StatusSuspended as u32 {
            return status;
        }
        // Check mixed calls between RemapMemBuffer and AppendToMemBuffer.
        if !check_mem_buffer_mode(&mut (*idec).mem, MemBufferMode::MemModeMap) {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }
        // Make the memory buffer point to the new buffer
        if !remap_mem_buffer(idec, data, data_size) {
            return VP8StatusCode::Vp8StatusInvalidParam;
        }
        idecode(idec)
    }
}

//------------------------------------------------------------------------------

#[must_use]
fn get_output_buffer(idec: *const WebPIDecoder) -> *const WebPDecBuffer {
    if idec.is_null() {
        return ptr::null();
    }
    let idec = unsafe { &*idec };
    if idec.dec.is_null() {
        return ptr::null();
    }
    if idec.state <= DecState::StateVp8Parts0
        || idec.state == DecState::StateVp8lHeader
        || idec.state == DecState::StateError
    {
        return ptr::null();
    }
    if !idec.final_output.is_null() {
        return ptr::null(); // not yet slow-copied
    }
    idec.params.output
}

/// Generic call to retrieve information about the displayable area.
/// If non NULL, the left/top/width/height pointers are filled with the visible
/// rectangular area so far.
/// Returns NULL in case the incremental decoder object is in an invalid state.
/// Otherwise returns the pointer to the internal representation. This structure
/// is read-only, tied to WebPIDecoder's lifespan and should not be modified.
#[must_use]
#[unsafe(export_name = prefix!(WebPIDecodedArea))]
pub unsafe extern "C" fn WebPIDecodedArea(
    idec: *const WebPIDecoder,
    left: *mut c_int,
    top: *mut c_int,
    width: *mut c_int,
    height: *mut c_int,
) -> *const WebPDecBuffer {
    unsafe {
        let src = get_output_buffer(idec);
        if !left.is_null() {
            *left = 0;
        }
        if !top.is_null() {
            *top = 0;
        }
        if !src.is_null() {
            if !width.is_null() {
                *width = (*src).width;
            }
            if !height.is_null() {
                *height = (*idec).params.last_y;
            }
        } else {
            if !width.is_null() {
                *width = 0;
            }
            if !height.is_null() {
                *height = 0;
            }
        }
        src
    }
}

/// Returns the RGB/A image decoded so far. Returns NULL if output params
/// are not initialized yet. The RGB/A output type corresponds to the colorspace
/// specified during call to WebPINewDecoder() or WebPINewRGB().
/// *last_y is the index of last decoded row in raster scan order. Some pointers
/// (*last_y, *width etc.) can be NULL if corresponding information is not
/// needed. The values in these pointers are only valid on successful (non-NULL)
/// return.
#[must_use]
#[unsafe(export_name = prefix!(WebPIDecGetRGB))]
pub unsafe extern "C" fn WebPIDecGetRGB(
    idec: *const WebPIDecoder,
    last_y: *mut c_int,
    width: *mut c_int,
    height: *mut c_int,
    stride: *mut c_int,
) -> *mut u8 {
    unsafe {
        let src = get_output_buffer(idec);
        if src.is_null() {
            return ptr::null_mut();
        }
        if (*src).colorspace >= WebpCspMode::MODE_YUV {
            return ptr::null_mut();
        }

        if !last_y.is_null() {
            *last_y = (*idec).params.last_y;
        }
        if !width.is_null() {
            *width = (*src).width;
        }
        if !height.is_null() {
            *height = (*src).height;
        }
        if !stride.is_null() {
            *stride = (*src).u.rgba.stride;
        }

        (*src).u.rgba.rgba
    }
}

/// Same as above function (WebPIDecGetRGB) to get a YUVA image. Returns pointer to the luma
/// plane or NULL in case of error. If there is no alpha information
/// the alpha pointer '*a' will be returned NULL.
#[must_use]
#[unsafe(export_name = prefix!(WebPIDecGetYUVA))]
pub unsafe extern "C" fn WebPIDecGetYUVA(
    idec: *const WebPIDecoder,
    last_y: *mut c_int,
    u: *mut *mut u8,
    v: *mut *mut u8,
    a: *mut *mut u8,
    width: *mut c_int,
    height: *mut c_int,
    stride: *mut c_int,
    uv_stride: *mut c_int,
    a_stride: *mut c_int,
) -> *mut u8 {
    unsafe {
        let src = get_output_buffer(idec);
        if src.is_null() {
            return ptr::null_mut();
        }
        if (*src).colorspace < WebpCspMode::MODE_YUV {
            return ptr::null_mut();
        }

        if !last_y.is_null() {
            *last_y = (*idec).params.last_y;
        }
        if !u.is_null() {
            *u = (*src).u.yuva.u;
        }
        if !v.is_null() {
            *v = (*src).u.yuva.v;
        }
        if !a.is_null() {
            *a = (*src).u.yuva.a;
        }
        if !width.is_null() {
            *width = (*src).width;
        }
        if !height.is_null() {
            *height = (*src).height;
        }
        if !stride.is_null() {
            *stride = (*src).u.yuva.y_stride;
        }
        if !uv_stride.is_null() {
            *uv_stride = (*src).u.yuva.u_stride;
        }
        if !a_stride.is_null() {
            *a_stride = (*src).u.yuva.a_stride;
        }

        (*src).u.yuva.y
    }
}

/// Set the custom IO function pointers and user-data. The setter for IO hooks
/// should be called before initiating incremental decoding. Returns true if
/// WebPIDecoder object is successfully modified, false otherwise.
pub unsafe fn webpi_set_io_hooks(
    idec: *mut WebPIDecoder,
    put: VP8IoPutHook,
    setup: VP8IoSetupHook,
    teardown: VP8IoTeardownHook,
    user_data: *mut c_void,
) -> c_int {
    if idec.is_null() || unsafe { (*idec).state } > DecState::StateWebpHeader {
        return 0;
    }
    let idec = unsafe { &mut *idec };

    idec.io.put = put;
    idec.io.setup = setup;
    idec.io.teardown = teardown;
    idec.io.opaque = user_data;

    1
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {

    use crate::dec::idec_dec::{
        DecState, WebPIAppend, WebPIDelete, WebPINewDecoder, WebPINewRGB, WebPINewYUV,
        WebPINewYUVA, WebPIUpdate,
    };
    use crate::dec::{VP8IoPutHook, VP8IoSetupHook, VP8IoTeardownHook};
    use crate::webp::decode::{VP8StatusCode, WebpCspMode};
    use googletest::prelude::*;
    use libc::{c_int, c_void};
    use std::ptr;

    #[gtest]
    fn test_webp_i_new_decoder() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            verify_eq!((*idec).state, DecState::StateWebpHeader)?;
            verify_false!((*idec).is_lossless)?;
            verify_eq!((*idec).dec, ptr::null_mut())?;
        }
        unsafe { WebPIDelete(idec) };
        Ok(())
    }

    #[gtest]
    fn test_webp_i_new_rgb() -> Result<()> {
        // No external buffer
        let idec = unsafe { WebPINewRGB(WebpCspMode::MODE_RGBA, ptr::null_mut(), 0, 0) };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            verify_eq!((*idec).output.colorspace, WebpCspMode::MODE_RGBA)?;
            verify_eq!((*idec).output.is_external_memory, 0)?;
        }
        unsafe { WebPIDelete(idec) };

        // External buffer
        let mut buf = [0u8; 100];
        let idec = unsafe { WebPINewRGB(WebpCspMode::MODE_BGRA, buf.as_mut_ptr(), 100, 10) };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            verify_eq!((*idec).output.colorspace, WebpCspMode::MODE_BGRA)?;
            verify_eq!((*idec).output.is_external_memory, 1)?;
            verify_eq!((*idec).output.u.rgba.rgba, buf.as_mut_ptr())?;
            verify_eq!((*idec).output.u.rgba.size, 100)?;
            verify_eq!((*idec).output.u.rgba.stride, 10)?;
        }
        unsafe { WebPIDelete(idec) };

        // Invalid CSP
        let idec = unsafe { WebPINewRGB(WebpCspMode::MODE_YUV, ptr::null_mut(), 0, 0) };
        verify_eq!(idec, ptr::null_mut())?;

        // External buffer with invalid stride
        let idec = unsafe { WebPINewRGB(WebpCspMode::MODE_RGBA, buf.as_mut_ptr(), 100, 0) };
        verify_eq!(idec, ptr::null_mut())?;

        // External buffer with invalid size
        let idec = unsafe { WebPINewRGB(WebpCspMode::MODE_RGBA, buf.as_mut_ptr(), 0, 10) };
        verify_eq!(idec, ptr::null_mut())?;

        Ok(())
    }

    #[gtest]
    fn test_webp_i_new_yuva() -> Result<()> {
        // No external buffer
        let idec = unsafe {
            WebPINewYUVA(
                ptr::null_mut(),
                0,
                0,
                ptr::null_mut(),
                0,
                0,
                ptr::null_mut(),
                0,
                0,
                ptr::null_mut(),
                0,
                0,
            )
        };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            verify_eq!((*idec).output.colorspace, WebpCspMode::MODE_YUVA)?;
            verify_eq!((*idec).output.is_external_memory, 0)?;
        }
        unsafe { WebPIDelete(idec) };

        // External buffer
        let mut y = [0u8; 100];
        let mut u = [0u8; 50];
        let mut v = [0u8; 50];
        let mut a = [0u8; 100];
        let idec = unsafe {
            WebPINewYUVA(
                y.as_mut_ptr(),
                100,
                10,
                u.as_mut_ptr(),
                50,
                5,
                v.as_mut_ptr(),
                50,
                5,
                a.as_mut_ptr(),
                100,
                10,
            )
        };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            verify_eq!((*idec).output.colorspace, WebpCspMode::MODE_YUVA)?;
            verify_eq!((*idec).output.is_external_memory, 1)?;
            verify_eq!((*idec).output.u.yuva.y, y.as_mut_ptr())?;
            verify_eq!((*idec).output.u.yuva.u, u.as_mut_ptr())?;
            verify_eq!((*idec).output.u.yuva.v, v.as_mut_ptr())?;
            verify_eq!((*idec).output.u.yuva.a, a.as_mut_ptr())?;
        }
        unsafe { WebPIDelete(idec) };

        // External buffer with null alpha, should be YUV
        let idec = unsafe {
            WebPINewYUVA(
                y.as_mut_ptr(),
                100,
                10,
                u.as_mut_ptr(),
                50,
                5,
                v.as_mut_ptr(),
                50,
                5,
                ptr::null_mut(),
                0,
                0,
            )
        };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            verify_eq!((*idec).output.colorspace, WebpCspMode::MODE_YUV)?;
            verify_eq!((*idec).output.is_external_memory, 1)?;
            verify_eq!((*idec).output.u.yuva.y, y.as_mut_ptr())?;
            verify_eq!((*idec).output.u.yuva.u, u.as_mut_ptr())?;
            verify_eq!((*idec).output.u.yuva.v, v.as_mut_ptr())?;
            verify_eq!((*idec).output.u.yuva.a, ptr::null_mut())?;
        }
        unsafe { WebPIDelete(idec) };
        Ok(())
    }

    #[gtest]
    fn test_webp_i_delete() -> Result<()> {
        unsafe {
            WebPIDelete(ptr::null_mut());
            let idec = WebPINewDecoder(ptr::null_mut());
            WebPIDelete(idec);
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_i_append_update_suspended() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        verify_ne!(idec, ptr::null_mut())?;

        let data = [0u8; 10];
        let status = unsafe { WebPIAppend(idec, data.as_ptr(), data.len()) };
        verify_eq!(status, VP8StatusCode::Vp8StatusSuspended)?;

        unsafe { WebPIDelete(idec) };

        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        verify_ne!(idec, ptr::null_mut())?;

        let data = [0u8; 10];
        let status = unsafe { WebPIUpdate(idec, data.as_ptr(), data.len()) };
        verify_eq!(status, VP8StatusCode::Vp8StatusSuspended)?;

        unsafe { WebPIDelete(idec) };
        Ok(())
    }

    unsafe extern "C" fn dummy_put(_io: *const crate::dec::VP8Io) -> c_int {
        42
    }
    unsafe extern "C" fn dummy_setup(_io: *mut crate::dec::VP8Io) -> c_int {
        43
    }
    unsafe extern "C" fn dummy_teardown(io: *const crate::dec::VP8Io) {
        if !io.is_null() && !unsafe { (*io).opaque.is_null() } {
            let p = unsafe { (*io).opaque as *mut c_int };
            unsafe { *p = 44 };
        }
    }

    #[gtest]
    fn test_webp_i_set_io_hooks() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        verify_ne!(idec, ptr::null_mut())?;
        let mut user_data: c_int = 123;
        let user_data_ptr = (&raw mut user_data).cast::<c_void>();

        let put: VP8IoPutHook = Some(dummy_put);
        let setup: VP8IoSetupHook = Some(dummy_setup);
        let teardown: VP8IoTeardownHook = Some(dummy_teardown);

        let result = unsafe { webpi_set_io_hooks(idec, put, setup, teardown, user_data_ptr) };
        verify_eq!(result, 1)?;
        unsafe {
            let mut test_io = (*idec).io.clone();
            verify_eq!((*idec).io.opaque, user_data_ptr)?;
            verify_true!((*idec).io.put.is_some())?;
            verify_eq!(((*idec).io.put.unwrap())(&test_io), 42)?;

            verify_true!((*idec).io.setup.is_some())?;
            verify_eq!(((*idec).io.setup.unwrap())(&mut test_io), 43)?;

            verify_true!((*idec).io.teardown.is_some())?;
            ((*idec).io.teardown.unwrap())(&test_io);
            verify_eq!(user_data, 44)?;
        }

        // Setting hooks after state changes should fail
        unsafe {
            (*idec).state = DecState::StateVp8Header;
        }
        let result = unsafe { webpi_set_io_hooks(idec, None, None, None, ptr::null_mut()) };
        verify_eq!(result, 0)?;

        unsafe { WebPIDelete(idec) };
        Ok(())
    }

    use super::error_status_lossless;
    use super::get_output_buffer;
    use crate::dec::idec_dec::webpi_set_io_hooks;
    use crate::dec::vp8_dec::vp8_init_io;

    #[gtest]
    fn test_error_status_lossless() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        unsafe {
            (*idec).state = DecState::StateVp8lHeader;

            let status = error_status_lossless(idec, VP8StatusCode::Vp8StatusSuspended);
            verify_eq!(status, VP8StatusCode::Vp8StatusSuspended)?;

            (*idec).state = DecState::StateVp8lHeader;
            let status = error_status_lossless(idec, VP8StatusCode::Vp8StatusNotEnoughData);
            verify_eq!(status, VP8StatusCode::Vp8StatusSuspended)?;

            (*idec).state = DecState::StateVp8lHeader;
            let status = error_status_lossless(idec, VP8StatusCode::Vp8StatusBitstreamError);
            verify_eq!(status, VP8StatusCode::Vp8StatusBitstreamError)?;
            verify_eq!((*idec).state, DecState::StateError)?;

            WebPIDelete(idec);
        }
        Ok(())
    }

    #[gtest]
    fn test_webp_idelete_lossy() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        verify_ne!(idec, ptr::null_mut())?;
        unsafe {
            (*idec).is_lossless = false;
            (*idec).dec = crate::dec::vp8_new() as *mut c_void;
            verify_ne!((*idec).dec, ptr::null_mut())?;
            (*((*idec).dec as *mut crate::dec::vp8i_dec::VP8Decoder)).mem =
                crate::utils::webp_safe_malloc(1, 100);
            (*((*idec).dec as *mut crate::dec::vp8i_dec::VP8Decoder)).mem_size = 100;
        }
        unsafe { WebPIDelete(idec) };
        Ok(())
    }

    #[gtest]
    fn test_get_output_buffer_rgb() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        let idec_mut = unsafe { &mut *idec };
        unsafe {
            idec_mut.is_lossless = false;
            idec_mut.dec = crate::dec::vp8_new() as *mut c_void;
        }
        verify_ne!(idec_mut.dec, ptr::null_mut())?;
        idec_mut.state = DecState::StateVp8Data;
        idec_mut.output.colorspace = WebpCspMode::MODE_RGBA;
        idec_mut.output.width = 10;
        idec_mut.output.height = 10;
        idec_mut.output.u.rgba.stride = 40;
        let mut buf = [0u8; 400];
        idec_mut.output.u.rgba.rgba = buf.as_mut_ptr();
        idec_mut.params.output = &mut idec_mut.output;

        let mut last_y = 0;
        let mut width = 0;
        let mut height = 0;
        let mut stride = 0;
        let rgb_ptr = unsafe {
            crate::dec::idec_dec::WebPIDecGetRGB(
                idec_mut,
                &mut last_y,
                &mut width,
                &mut height,
                &mut stride,
            )
        };
        verify_eq!(rgb_ptr, buf.as_mut_ptr())?;
        verify_eq!(width, 10)?;
        verify_eq!(height, 10)?;
        verify_eq!(stride, 40)?;
        verify_eq!(last_y, 0)?;

        idec_mut.output.colorspace = WebpCspMode::MODE_YUV;
        let rgb_ptr = unsafe {
            crate::dec::idec_dec::WebPIDecGetRGB(
                idec_mut,
                &mut last_y,
                &mut width,
                &mut height,
                &mut stride,
            )
        };
        verify_eq!(rgb_ptr, ptr::null_mut())?;
        unsafe { WebPIDelete(idec) };
        Ok(())
    }

    #[gtest]
    fn test_get_output_buffer_yuva() -> Result<()> {
        let idec = unsafe { WebPINewDecoder(ptr::null_mut()) };
        let idec_mut = unsafe { &mut *idec };
        unsafe {
            idec_mut.is_lossless = false;
            idec_mut.dec = crate::dec::vp8_new() as *mut c_void;
        }
        verify_ne!(idec_mut.dec, ptr::null_mut())?;
        idec_mut.state = DecState::StateVp8Data;
        idec_mut.output.colorspace = WebpCspMode::MODE_YUVA;
        idec_mut.output.width = 10;
        idec_mut.output.height = 10;
        idec_mut.output.u.yuva.y_stride = 10;
        idec_mut.output.u.yuva.u_stride = 5;
        idec_mut.output.u.yuva.v_stride = 5;
        idec_mut.output.u.yuva.a_stride = 10;
        let mut y_buf = [0u8; 100];
        let mut u_buf = [0u8; 25];
        let mut v_buf = [0u8; 25];
        let mut a_buf = [0u8; 100];
        idec_mut.output.u.yuva.y = y_buf.as_mut_ptr();
        idec_mut.output.u.yuva.u = u_buf.as_mut_ptr();
        idec_mut.output.u.yuva.v = v_buf.as_mut_ptr();
        idec_mut.output.u.yuva.a = a_buf.as_mut_ptr();
        idec_mut.params.output = &mut idec_mut.output;

        let mut y = ptr::null_mut();
        let mut u = ptr::null_mut();
        let mut v = ptr::null_mut();
        let mut a = ptr::null_mut();
        let mut last_y = 0;
        let mut width = 0;
        let mut height = 0;
        let mut stride = 0;
        let mut uv_stride = 0;
        let mut a_stride = 0;
        y = unsafe {
            crate::dec::idec_dec::WebPIDecGetYUVA(
                idec_mut,
                &mut last_y,
                &mut u,
                &mut v,
                &mut a,
                &mut width,
                &mut height,
                &mut stride,
                &mut uv_stride,
                &mut a_stride,
            )
        };
        verify_eq!(y, y_buf.as_mut_ptr())?;
        verify_eq!(u, u_buf.as_mut_ptr())?;
        verify_eq!(v, v_buf.as_mut_ptr())?;
        verify_eq!(a, a_buf.as_mut_ptr())?;
        verify_eq!(width, 10)?;
        verify_eq!(height, 10)?;
        verify_eq!(stride, 10)?;
        verify_eq!(uv_stride, 5)?;
        verify_eq!(a_stride, 10)?;
        verify_eq!(last_y, 0)?;

        idec_mut.output.colorspace = WebpCspMode::MODE_RGB;
        y = unsafe {
            crate::dec::idec_dec::WebPIDecGetYUVA(
                idec_mut,
                &mut last_y,
                &mut u,
                &mut v,
                &mut a,
                &mut width,
                &mut height,
                &mut stride,
                &mut uv_stride,
                &mut a_stride,
            )
        };
        verify_eq!(y, ptr::null_mut())?;
        unsafe { WebPIDelete(idec) };
        Ok(())
    }
}
