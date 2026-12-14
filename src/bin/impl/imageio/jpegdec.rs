// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! JPEG decode.

#![deny(unsafe_code)]

use libc::{c_int, size_t, uint8_t};
#[cfg(feature = "have_jpeg")]
use libc::{c_long, c_uint, c_void, free, malloc};
#[cfg(feature = "have_jpeg")]
use std::marker::PhantomData;
#[cfg(feature = "have_jpeg")]
use std::mem::{self, MaybeUninit};
#[cfg(feature = "have_jpeg")]
use std::ptr::{null, null_mut};
#[cfg(feature = "have_jpeg")]
use std::slice;

#[cfg(feature = "have_jpeg")]
use crate::example_format_decode::imageio_util::ImgIoUtilCheckSizeArgumentsOverflow;
#[cfg(feature = "have_jpeg")]
use crate::example_format_decode::jpeg_ffi::*;
use crate::example_format_decode::metadata::Metadata;
#[cfg(feature = "have_jpeg")]
use crate::example_format_decode::metadata::MetadataPayload;
use webp_rs::webp::encode::WebPPicture;
#[cfg(feature = "have_jpeg")]
use webp_rs::webp::encode::WebPPictureImportRGB;

// -----------------------------------------------------------------------------
// Metadata processing

#[cfg(feature = "have_jpeg")]
#[derive(Copy, Clone, Default)]
struct IccpSegment<'data> {
    data: &'data [u8],
    /// This segment's sequence number [1, 255] for use in reassembly.
    seq: u8,
}

#[cfg(feature = "have_jpeg")]
#[derive(Clone)]
struct JpegMarkerIter<'dinfo> {
    next: jpeg_saved_marker_ptr,
    _marker: PhantomData<&'dinfo jpeg_marker_struct>,
}

#[cfg(feature = "have_jpeg")]
impl<'dinfo> JpegMarkerIter<'dinfo> {
    /// Creates an iterator over the saved marker linked list in `dinfo`.
    ///
    /// # Safety
    ///
    /// `dinfo.marker_list` must be null or point to the head of a valid, acyclic
    /// singly-linked list of initialized `jpeg_marker_struct` nodes valid for
    /// immutable reads for lifetime `'dinfo`. Each node with non-null `data` and
    /// `data_length > 0` must have `data` point to at least `data_length`
    /// consecutive initialized `u8` bytes (with `data_length <= isize::MAX`)
    /// within a single live allocation, valid for immutable reads for `'dinfo`.
    #[allow(unsafe_code)]
    unsafe fn new(dinfo: &'dinfo jpeg_decompress_struct) -> Self {
        Self { next: dinfo.marker_list, _marker: PhantomData }
    }
}

#[cfg(feature = "have_jpeg")]
impl<'dinfo> Iterator for JpegMarkerIter<'dinfo> {
    type Item = (u8, &'dinfo [u8]);

    #[allow(unsafe_code)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next.is_null() || !self.next.is_aligned() {
            self.next = null_mut();
            return None;
        }
        // SAFETY: `self.next` is non-null and aligned (checked above), and by
        // `JpegMarkerIter::new`'s `# Safety` contract it points to a live,
        // initialized `jpeg_marker_struct` valid for immutable reads for `'dinfo`.
        let node = unsafe { &*self.next };
        self.next = node.next;
        let len = node.data_length as usize;
        let data = if node.data.is_null() || len == 0 || len > isize::MAX as usize {
            &[]
        } else {
            // SAFETY: `node.data` is non-null, `0 < len <= isize::MAX` (checked above),
            // `u8` has alignment 1, and by `JpegMarkerIter::new`'s `# Safety` contract
            // `node.data` points to `len` consecutive initialized `u8` bytes valid
            // for immutable reads for `'dinfo`.
            unsafe { slice::from_raw_parts(node.data, len) }
        };
        Some((node.marker, data))
    }
}

#[cfg(feature = "have_jpeg")]
#[allow(unsafe_code)]
unsafe fn save_metadata_markers(dinfo: j_decompress_ptr) -> c_int {
    let max_marker_length: c_uint = 0xffff;
    // SAFETY: `dinfo` points to an active `jpeg_decompress_struct` with valid `err`.
    unsafe {
        if ImgIoJpegSaveMarkers(dinfo, JPEG_APP1, max_marker_length) == 0 {
            return 0;
        }
        ImgIoJpegSaveMarkers(dinfo, JPEG_APP2, max_marker_length)
    }
}

/// Allocates a `libc::malloc` buffer holding the concatenation of `segments`
/// and stores it in `iccp`.
#[cfg(feature = "have_jpeg")]
fn copy_iccp_segments(segments: &[IccpSegment<'_>], iccp: &mut MetadataPayload) -> bool {
    let Some(total_size) =
        segments.iter().try_fold(0usize, |acc, seg| acc.checked_add(seg.data.len()))
    else {
        return false;
    };
    if total_size == 0 || total_size > isize::MAX as usize {
        return false;
    }
    // SAFETY: `total_size > 0` (checked above).
    #[allow(unsafe_code)]
    let bytes = unsafe { malloc(total_size) }.cast::<u8>();
    if bytes.is_null() {
        return false;
    }
    // SAFETY: `bytes` is non-null (checked above), `MaybeUninit<u8>` has alignment 1
    // and requires no initialization, `total_size <= isize::MAX as usize` (checked
    // above), and `bytes` is an exclusively owned fresh `malloc` allocation of
    // `total_size` bytes.
    #[allow(unsafe_code)]
    let out = unsafe { slice::from_raw_parts_mut(bytes.cast::<MaybeUninit<u8>>(), total_size) };
    let mut rest = out;
    for seg in segments {
        let Some((dst, tail)) = rest.split_at_mut_checked(seg.data.len()) else {
            // SAFETY: `bytes` was allocated by `malloc` above and is not yet stored in `iccp`.
            #[allow(unsafe_code)]
            unsafe {
                free(bytes.cast::<c_void>());
            }
            return false;
        };
        for (slot, &byte) in dst.iter_mut().zip(seg.data) {
            slot.write(byte);
        }
        rest = tail;
    }
    iccp.bytes = bytes;
    iccp.size = total_size;
    true
}

/// Extracts ICC profile segments from `markers`, reassembling and storing them in `iccp`.
/// Returns `true` on success and `false` for memory errors and corrupt profiles.
#[cfg(feature = "have_jpeg")]
fn store_iccp<'data>(
    markers: impl IntoIterator<Item = (u8, &'data [u8])>,
    iccp: &mut MetadataPayload,
) -> bool {
    // ICC.1:2010-12 (4.3.0.0) Annex B.4 Embedding ICC Profiles in JPEG files
    const ICCP_SIGNATURE: &[u8] = b"ICC_PROFILE\0";
    let mut expected_count: u8 = 0;
    let mut actual_count: usize = 0;
    let mut seq_max: u8 = 0;
    let mut seen_seqs = [false; 255];
    let mut iccp_segments = [IccpSegment::default(); 255];

    for (marker, data) in markers {
        if marker != JPEG_APP2 as u8 {
            continue;
        }
        let Some(rest) = data.strip_prefix(ICCP_SIGNATURE) else {
            continue;
        };
        let [seq, count, payload @ ..] = rest else {
            continue;
        };
        if payload.is_empty() {
            continue;
        }
        let (seq, count) = (*seq, *count);

        if count == 0 || seq == 0 {
            eprintln!(
                "[ICCP] size ({}) / count ({}) / sequence number ({}) cannot be 0!",
                payload.len() as c_int,
                seq,
                count
            );
            return false;
        }

        if expected_count == 0 {
            expected_count = count;
        } else if expected_count != count {
            eprintln!("[ICCP] Inconsistent segment count ({} / {})!", expected_count, count);
            return false;
        }

        let Some(seq_idx) = seq.checked_sub(1).map(usize::from) else {
            return false;
        };
        let Some(seen) = seen_seqs.get_mut(seq_idx) else {
            return false;
        };
        if *seen {
            eprintln!("[ICCP] Duplicate segment number ({})!", seq);
            return false;
        }
        let Some(slot) = iccp_segments.get_mut(actual_count) else {
            return false;
        };
        *seen = true;

        *slot = IccpSegment { data: payload, seq };
        seq_max = seq_max.max(seq);
        actual_count += 1;
    }

    if actual_count == 0 {
        return true;
    }
    if usize::from(seq_max) != actual_count {
        eprintln!("[ICCP] Discontinuous segments, expected: {} actual: {}!", actual_count, seq_max);
        return false;
    }
    if usize::from(expected_count) != actual_count {
        eprintln!(
            "[ICCP] Segment count: {} does not match expected: {}!",
            actual_count, expected_count
        );
        return false;
    }

    let Some(active_segments) = iccp_segments.get_mut(..actual_count) else {
        return false;
    };
    // The segments may appear out of order in the file; sort them based on
    // sequence number before assembling the payload.
    active_segments.sort_unstable_by_key(|seg| seg.seq);

    copy_iccp_segments(active_segments, iccp)
}

/// Extracts ICCP, EXIF, and XMP metadata from JPEG `markers` into `metadata`.
/// Returns `true` on success and `false` for memory errors and corrupt profiles.
#[cfg(feature = "have_jpeg")]
fn extract_metadata_from_markers<'data, I>(markers: I, metadata: &mut Metadata) -> bool
where
    I: IntoIterator<Item = (u8, &'data [u8])>,
    I::IntoIter: Clone,
{
    // Exif 2.2 Section 4.7.2 Interoperability Structure of APP1 ...
    const EXIF_SIGNATURE: &[u8] = b"Exif\0\0";
    // XMP Specification Part 3 Section 3 Embedding XMP Metadata ... #JPEG
    // TODO(jzern): Add support for 'ExtendedXMP'.
    const XMP_SIGNATURE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

    let iter = markers.into_iter();
    // Treat ICC profiles separately as they may be segmented and out of order.
    if !store_iccp(iter.clone(), &mut metadata.iccp) {
        return false;
    }

    for (marker, data) in iter {
        if marker != JPEG_APP1 as u8 {
            continue;
        }
        for (signature, name, payload) in [
            (EXIF_SIGNATURE, "Exif", &mut metadata.exif),
            (XMP_SIGNATURE, "http://ns.adobe.com/xap/1.0/", &mut metadata.xmp),
        ] {
            if let Some(marker_data) = data.strip_prefix(signature)
                && !marker_data.is_empty()
            {
                if payload.bytes.is_null() {
                    if !payload.copy_from(marker_data) {
                        return false;
                    }
                } else {
                    eprintln!("Ignoring additional '{name}' marker");
                }
            }
        }
    }
    true
}

/// Returns `true` on success and `false` for memory errors and corrupt profiles.
/// The caller must use `metadata.free()` on `metadata` in all cases.
///
/// # Safety
///
/// `dinfo` must satisfy [`JpegMarkerIter::new`]'s `# Safety` contract for its
/// `marker_list`.
#[cfg(feature = "have_jpeg")]
#[allow(unsafe_code)]
unsafe fn extract_metadata_from_jpeg(
    dinfo: &jpeg_decompress_struct,
    metadata: &mut Metadata,
) -> bool {
    // SAFETY: Caller guarantees `dinfo.marker_list` satisfies `JpegMarkerIter::new`.
    let markers = unsafe { JpegMarkerIter::new(dinfo) };
    extract_metadata_from_markers(markers, metadata)
}

// -----------------------------------------------------------------------------
// JPEG decoding

// libjpeg calls my_error_exit() and the context_*() callbacks below through
// the C forwarders in imageio/jpeg_cfi_shims.c, which refer to them by their
// exported names and manage setjmp()/longjmp() strictly in C frames.

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature,
// and passes a valid `j_common_ptr` with non-null `err`.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ImgIoJpegErrorExit))]
unsafe extern "C" fn my_error_exit(dinfo: j_common_ptr) {
    #[cfg(not(fuzzing))]
    unsafe {
        let err = (*dinfo).err;
        let msg_code: c_int = (*err).msg_code;
        eprint!("libjpeg error: ");
        if let Some(output_message) = (*err).output_message {
            output_message(dinfo);
        }
        if msg_code == JERR_INPUT_EOF || msg_code == JERR_FILE_READ {
            eprintln!("`jpegtran -copy all` MAY be able to process this file.");
        }
    }
    #[cfg(fuzzing)]
    let _ = dinfo;
}

#[cfg(feature = "have_jpeg")]
#[derive(Default)]
#[repr(C)]
struct JPEGReadContext {
    pub pub_mgr: jpeg_source_mgr,
    pub data: *const uint8_t,
    pub data_size: size_t,
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ImgIoJpegContextInit))]
unsafe extern "C" fn context_init(cinfo: j_decompress_ptr) {
    unsafe {
        let ctx: *mut JPEGReadContext = (*cinfo).src as *mut JPEGReadContext;
        (*ctx).pub_mgr.next_input_byte = (*ctx).data;
        (*ctx).pub_mgr.bytes_in_buffer = (*ctx).data_size;
    }
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature,
// and triggers `(*cinfo->err->error_exit)(cinfo)` in C when `FALSE` is returned.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ImgIoJpegContextFill))]
unsafe extern "C" fn context_fill(cinfo: j_decompress_ptr) -> c_int {
    // we shouldn't get here.
    unsafe {
        (*(*cinfo).err).msg_code = JERR_FILE_READ;
    }
    FALSE
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ImgIoJpegContextSkip))]
unsafe extern "C" fn context_skip(cinfo: j_decompress_ptr, jump_size: c_long) {
    unsafe {
        let ctx: *mut JPEGReadContext = (*cinfo).src as *mut JPEGReadContext;
        if jump_size <= 0 {
            return;
        }
        let mut jump: size_t = jump_size as size_t;
        if jump > (*ctx).pub_mgr.bytes_in_buffer {
            // Don't overflow the buffer.
            jump = (*ctx).pub_mgr.bytes_in_buffer;
        }
        (*ctx).pub_mgr.bytes_in_buffer -= jump;
        (*ctx).pub_mgr.next_input_byte = (*ctx).pub_mgr.next_input_byte.add(jump);
    }
}

#[cfg(feature = "have_jpeg")]
// SAFETY: Only jpeg_cfi_shims.c refers to this symbol, with this signature.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ImgIoJpegContextTerm))]
unsafe extern "C" fn context_term(_cinfo: j_decompress_ptr) {}

#[cfg(feature = "have_jpeg")]
fn context_setup(cinfo: &mut jpeg_decompress_struct, ctx: &mut JPEGReadContext) {
    ctx.pub_mgr.init_source = Some(ImgIoJpegContextInitShim);
    ctx.pub_mgr.fill_input_buffer = Some(ImgIoJpegContextFillShim);
    ctx.pub_mgr.skip_input_data = Some(ImgIoJpegContextSkipShim);
    ctx.pub_mgr.resync_to_restart = Some(jpeg_resync_to_restart);
    ctx.pub_mgr.term_source = Some(ImgIoJpegContextTermShim);
    ctx.pub_mgr.bytes_in_buffer = 0;
    ctx.pub_mgr.next_input_byte = null();
    // Cast the whole-struct pointer so `cinfo.src` retains provenance over
    // `ctx.data` and `ctx.data_size` for `context_*` callbacks.
    cinfo.src = (ctx as *mut JPEGReadContext).cast::<jpeg_source_mgr>();
}

/// Decodes a JPEG image into `pic` or queries dimensions into `width_out`/`height_out`.
///
/// # Safety
///
/// If `data` is non-null, it must be valid for immutable reads of `data_size`
/// bytes for the duration of the call. `pic` must be null or point to an
/// aligned, initialized, exclusively accessible `WebPPicture` valid for
/// `WebPPictureImportRGB`. `metadata` must be null or point to an aligned,
/// initialized (e.g. via `MetadataInit` with null or `malloc`-owned payload
/// pointers), exclusively accessible `Metadata` struct. `width_out` and
/// `height_out` must each be null or point to an aligned, writable,
/// exclusively accessible `c_int`.
#[cfg(feature = "have_jpeg")]
#[allow(unsafe_code)]
unsafe fn ReadJPEGInternal(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
    width_out: *mut c_int,
    height_out: *mut c_int,
) -> c_int {
    // SAFETY: `metadata` must be null or valid for `Metadata::free`; `dinfo`
    // must point to the local `jpeg_decompress_struct`; `err` must have been
    // allocated by `ImgIoJpegErrorMgrCreate` and not yet freed; `rgb` must be
    // null or an exclusively owned `malloc` allocation.
    unsafe fn goto_error(
        metadata: *mut Metadata,
        dinfo: *mut jpeg_decompress_struct,
        err: *mut jpeg_error_mgr,
        rgb: *mut uint8_t,
    ) -> c_int {
        if !metadata.is_null() {
            // SAFETY: `metadata` is non-null and valid per caller contract.
            unsafe { (*metadata).free() };
        }
        // SAFETY: `dinfo` points to the local `jpeg_decompress_struct`.
        unsafe { jpeg_destroy_decompress(dinfo) };
        // SAFETY: `err` was allocated by `ImgIoJpegErrorMgrCreate` and is no
        // longer referenced after `jpeg_destroy_decompress`.
        unsafe { ImgIoJpegErrorMgrDestroy(err) };
        // SAFETY: `rgb` is either null (a no-op in `free`) or an exclusively
        // owned `malloc` allocation from this function.
        unsafe { free(rgb.cast::<c_void>()) };
        0
    }

    if data.is_null() || data_size < 2 {
        return 0;
    }
    // SAFETY: `data` is non-null and `data_size >= 2` above, and `ReadJPEG` /
    // `ReadJpegDimensions` callers guarantee `data` is readable for `data_size` bytes.
    let header = unsafe { std::slice::from_raw_parts(data, 2) };
    if header[0] != 0xFF || header[1] != 0xD8 {
        return 0;
    }
    if pic.is_null() && (width_out.is_null() || height_out.is_null()) {
        return 0;
    }

    let _ = keep_alpha;
    // SAFETY: `ImgIoJpegErrorMgrCreate` allocates and initializes a C error
    // manager containing `<setjmp.h>` `jmp_buf`.
    let err_ptr = unsafe { ImgIoJpegErrorMgrCreate(if pic.is_null() { 1 } else { 0 }) };
    if err_ptr.is_null() {
        return 0;
    }

    // SAFETY: `jpeg_decompress_struct` is a `#[repr(C)]` struct of C
    // primitives, pointers, and byte arrays for which all-zero bytes is valid.
    let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
    let mut rgb: *mut uint8_t = null_mut();
    let mut ctx = JPEGReadContext { pub_mgr: jpeg_source_mgr::default(), data, data_size };

    let dinfo_ptr: *mut jpeg_decompress_struct = &raw mut dinfo;
    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    unsafe { (*dinfo_ptr).err = err_ptr };

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`
    // with `err` initialized.
    if unsafe { jpeg_create_decompress(dinfo_ptr) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }
    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`,
    // and no other pointer aliases it while `context_setup` runs.
    context_setup(unsafe { &mut *dinfo_ptr }, &mut ctx);
    if !metadata.is_null() {
        // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
        if unsafe { save_metadata_markers(dinfo_ptr) } == 0 {
            // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
            return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
        }
    }
    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`
    // with `err` and `src` configured.
    if unsafe { ImgIoJpegReadHeader(dinfo_ptr, TRUE) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    if !width_out.is_null() {
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let image_width = unsafe { (*dinfo_ptr).image_width };
        // SAFETY: `width_out` is non-null and valid for writes per
        // `ReadJpegDimensions` caller contract.
        unsafe { *width_out = image_width as c_int };
    }
    if !height_out.is_null() {
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let image_height = unsafe { (*dinfo_ptr).image_height };
        // SAFETY: `height_out` is non-null and valid for writes per
        // `ReadJpegDimensions` caller contract.
        unsafe { *height_out = image_height as c_int };
    }
    if pic.is_null() {
        // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
        unsafe { jpeg_destroy_decompress(dinfo_ptr) };
        // SAFETY: `err_ptr` was allocated by `ImgIoJpegErrorMgrCreate` and is no
        // longer referenced after `jpeg_destroy_decompress`.
        unsafe { ImgIoJpegErrorMgrDestroy(err_ptr) };
        return 1;
    }

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    unsafe { (*dinfo_ptr).out_color_space = JCS_RGB };
    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    unsafe { (*dinfo_ptr).do_fancy_upsampling = TRUE };

    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
    if unsafe { ImgIoJpegStartDecompress(dinfo_ptr) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    let output_components = unsafe { (*dinfo_ptr).output_components };
    if output_components != 3 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    let output_width = unsafe { (*dinfo_ptr).output_width };
    // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
    let output_height = unsafe { (*dinfo_ptr).output_height };
    let width: c_int = output_width as c_int;
    let height: c_int = output_height as c_int;
    let stride: i64 =
        output_width as i64 * output_components as i64 * mem::size_of::<uint8_t>() as i64;

    // SAFETY: `ImgIoUtilCheckSizeArgumentsOverflow` has no pointer preconditions.
    let size_ok = unsafe { ImgIoUtilCheckSizeArgumentsOverflow(stride as u64, height as usize) };
    if stride != stride as c_int as i64 || size_ok == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }

    // SAFETY: `stride` fits in `c_int`, `libjpeg` bounds `output_width` and
    // `output_height` within `JPEG_MAX_DIMENSION` (65500), and
    // `ImgIoUtilCheckSizeArgumentsOverflow` ensures `(stride as size_t) * (height as size_t)`
    // fits within `size_t` / `isize` without overflow.
    rgb = unsafe { malloc((stride as size_t) * (height as size_t)) }.cast::<uint8_t>();
    if rgb.is_null() {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }
    let mut buffer: [*mut uint8_t; 1] = [rgb];

    loop {
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let scanline = unsafe { (*dinfo_ptr).output_scanline };
        // SAFETY: `dinfo_ptr` points to the live local `jpeg_decompress_struct`.
        let cur_height = unsafe { (*dinfo_ptr).output_height };
        if scanline >= cur_height {
            break;
        }
        let mut lines: c_uint = 0;
        // SAFETY: `dinfo_ptr` points to the decompressing `jpeg_decompress_struct`,
        // `buffer[0]` points to at least `stride` writable bytes for this row,
        // and `lines` is a valid writable `c_uint` local.
        if unsafe { ImgIoJpegReadScanlines(dinfo_ptr, buffer.as_mut_ptr(), 1, &raw mut lines) } == 0
            || lines != 1
        {
            // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
            return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
        }
        // SAFETY: `buffer[0]` advances by one `stride` within the `rgb`
        // allocation of `stride * height` bytes while `scanline < cur_height`.
        buffer[0] = unsafe { buffer[0].add(stride as usize) };
    }

    if !metadata.is_null() {
        // SAFETY: `dinfo_ptr` points to the initialized local `jpeg_decompress_struct`,
        // and no other reference aliases it at this point.
        let dinfo_ref = unsafe { &*dinfo_ptr };
        // SAFETY: `metadata` is non-null, aligned, initialized, and exclusively
        // accessible per `ReadJPEGInternal`'s `# Safety` contract.
        let metadata_ref = unsafe { &mut *metadata };
        // SAFETY: `dinfo_ref.marker_list` was populated by libjpeg and remains valid
        // for immutable reads until `jpeg_destroy_decompress`.
        if !unsafe { extract_metadata_from_jpeg(dinfo_ref, metadata_ref) } {
            eprintln!("Error extracting JPEG metadata!");
            // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
            return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
        }
    }

    // SAFETY: `dinfo_ptr` points to the decompressing `jpeg_decompress_struct`.
    if unsafe { ImgIoJpegFinishDecompress(dinfo_ptr) } == 0 {
        // SAFETY: `metadata`, `dinfo_ptr`, `err_ptr`, and `rgb` satisfy `goto_error`.
        return unsafe { goto_error(metadata, dinfo_ptr, err_ptr, rgb) };
    }
    // SAFETY: `dinfo_ptr` points to the initialized `jpeg_decompress_struct`.
    unsafe { jpeg_destroy_decompress(dinfo_ptr) };
    // SAFETY: `err_ptr` was allocated by `ImgIoJpegErrorMgrCreate` and is no
    // longer referenced after `jpeg_destroy_decompress`.
    unsafe { ImgIoJpegErrorMgrDestroy(err_ptr) };

    // WebP conversion.
    // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
    unsafe { (*pic).width = width };
    // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
    unsafe { (*pic).height = height };
    // SAFETY: `pic` is non-null and valid per `ReadJPEG` caller contract, and
    // `rgb` holds `height` rows of `stride` RGB bytes.
    let ok = unsafe { WebPPictureImportRGB(pic, rgb, stride as c_int) };
    if ok == 0 {
        // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
        unsafe { (*pic).width = 0 }; // WebPPictureImportRGB() barely touches 'pic' on failure.
                                     // SAFETY: `pic` is non-null and valid for writes per `ReadJPEG` caller contract.
        unsafe { (*pic).height = 0 }; // Just reset dimensions but keep any 'custom_ptr' etc.
        if !metadata.is_null() {
            // SAFETY: `metadata` is non-null and valid per caller contract.
            unsafe { (*metadata).free() }; // In case the caller forgets to free it on error.
        }
    }

    // SAFETY: `rgb` is an exclusively owned `malloc` allocation from this function.
    unsafe { free(rgb.cast::<c_void>()) };
    ok
}

/// Reads a JPEG image from `data` into `pic`, optionally extracting `metadata`.
/// Returns 1 on success and 0 on failure.
///
/// # Safety
///
/// If `data` is non-null, it must be valid for immutable reads of `data_size`
/// bytes without concurrent mutation for the duration of the call. `pic` must
/// be null or point to an aligned, initialized, exclusively accessible
/// `WebPPicture` valid for `WebPPictureImportRGB`. `metadata` must be null or
/// point to an aligned, initialized (e.g. via `MetadataInit` with null or
/// `malloc`-owned payload pointers), exclusively accessible `Metadata` struct.
#[cfg(feature = "have_jpeg")]
// SAFETY: Declared in imageio/jpegdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ReadJPEG))]
pub unsafe extern "C" fn ReadJPEG(
    data: *const uint8_t,
    data_size: size_t,
    pic: *mut WebPPicture,
    keep_alpha: c_int,
    metadata: *mut Metadata,
) -> c_int {
    if pic.is_null() {
        return 0;
    }
    // SAFETY: `data`, `pic`, and `metadata` satisfy `ReadJPEGInternal` per caller contract.
    unsafe { ReadJPEGInternal(data, data_size, pic, keep_alpha, metadata, null_mut(), null_mut()) }
}

/// Reads a JPEG header from 'data', returning the 'width' and 'height'.
/// Returns true on success.
///
/// # Safety
///
/// If `data` is non-null, it must be valid for immutable reads of `data_size`
/// bytes without concurrent mutation for the duration of the call. `width` and
/// `height` must each be null or point to an aligned, writable, exclusively
/// accessible `c_int`.
#[cfg(feature = "have_jpeg")]
// SAFETY: Declared in imageio/jpegdec.h; symbol name matches the C header.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ReadJpegDimensions))]
pub unsafe extern "C" fn ReadJpegDimensions(
    data: *const uint8_t,
    data_size: size_t,
    width: *mut c_int,
    height: *mut c_int,
) -> c_int {
    // SAFETY: `data`, `width`, and `height` satisfy `ReadJPEGInternal` per caller contract.
    unsafe { ReadJPEGInternal(data, data_size, null_mut(), 0, null_mut(), width, height) }
}

/// Reads a JPEG image from `data` into `pic`, optionally extracting `metadata`.
/// Returns 0 because JPEG support is not compiled in.
///
/// # Safety
///
/// Matches the C ABI signature in `imageio/jpegdec.h`.
#[cfg(not(feature = "have_jpeg"))]
// SAFETY: Declared in imageio/jpegdec.h; image_dec_cfi_shims.c calls it by this name.
// TODO(b/586036867): Remove this export once rustc emits the type hashes.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ReadJPEG))]
pub unsafe extern "C" fn ReadJPEG(
    _data: *const uint8_t,
    _data_size: size_t,
    _pic: *mut WebPPicture,
    _keep_alpha: c_int,
    _metadata: *mut Metadata,
) -> c_int {
    eprintln!(
        "JPEG support not compiled. Please install the libjpeg development package before building."
    );
    0
}

/// Reads a JPEG header from `data`, returning 0 because JPEG support is not compiled in.
///
/// # Safety
///
/// Matches the C ABI signature in `imageio/jpegdec.h`.
#[cfg(not(feature = "have_jpeg"))]
// SAFETY: Declared in imageio/jpegdec.h; symbol name matches the C header.
#[allow(unsafe_code)]
#[unsafe(export_name = prefix!(ReadJpegDimensions))]
pub unsafe extern "C" fn ReadJpegDimensions(
    _data: *const uint8_t,
    _data_size: size_t,
    _width: *mut c_int,
    _height: *mut c_int,
) -> c_int {
    0
}

#[cfg(all(test, feature = "have_jpeg"))]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use webp_rs::webp::encode::webp_picture_init;

    #[gtest]
    #[allow(unsafe_code)]
    fn context_setup_wires_whole_ctx_and_callbacks() {
        // SAFETY: `jpeg_decompress_struct` is valid when zeroed.
        let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
        let mut ctx = JPEGReadContext {
            pub_mgr: jpeg_source_mgr::default(),
            data: [1u8, 2, 3].as_ptr(),
            data_size: 3,
        };
        let expected_src = (&raw mut ctx).cast::<jpeg_source_mgr>();
        context_setup(&mut dinfo, &mut ctx);
        expect_eq!(dinfo.src, expected_src);
        expect_eq!(ctx.pub_mgr.bytes_in_buffer, 0);
        expect_true!(ctx.pub_mgr.next_input_byte.is_null());
        expect_true!(ctx.pub_mgr.init_source.is_some());
        expect_true!(ctx.pub_mgr.fill_input_buffer.is_some());
        expect_true!(ctx.pub_mgr.skip_input_data.is_some());
        expect_true!(ctx.pub_mgr.resync_to_restart.is_some());
        expect_true!(ctx.pub_mgr.term_source.is_some());
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn read_jpeg_rejects_invalid_inputs_and_recovers_from_longjmp() {
        let mut pic = WebPPicture::default();
        expect_eq!(webp_picture_init(&mut pic), 1);

        // SAFETY: Passing null/short buffers or valid stack locals satisfies `ReadJPEG`.
        unsafe {
            expect_eq!(ReadJPEG(null(), 0, &mut pic, 0, null_mut()), 0);
            expect_eq!(ReadJPEG([0xFFu8, 0xD8].as_ptr(), 2, null_mut(), 0, null_mut()), 0);

            let not_jpeg = [0x00u8, 0x01, 0x02, 0x03];
            expect_eq!(ReadJPEG(not_jpeg.as_ptr(), not_jpeg.len(), &mut pic, 0, null_mut()), 0);

            // Starts with JPEG SOI (0xFF 0xD8) so libjpeg enters decompression and
            // triggers my_error_exit -> longjmp -> goto_error.
            let truncated_jpeg = [0xFFu8, 0xD8, 0xFF, 0xDA, 0x00, 0x02];
            expect_eq!(
                ReadJPEG(truncated_jpeg.as_ptr(), truncated_jpeg.len(), &mut pic, 0, null_mut()),
                0
            );
        }
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn read_jpeg_dimensions_rejects_null_outputs_and_recovers_from_longjmp() {
        let mut w: c_int = -1;
        let mut h: c_int = -1;
        let truncated_jpeg = [0xFFu8, 0xD8, 0xFF, 0xD9];

        // SAFETY: Passing valid stack pointers or null outputs satisfies `ReadJpegDimensions`.
        unsafe {
            expect_eq!(
                ReadJpegDimensions(
                    truncated_jpeg.as_ptr(),
                    truncated_jpeg.len(),
                    null_mut(),
                    &mut h
                ),
                0
            );
            expect_eq!(
                ReadJpegDimensions(
                    truncated_jpeg.as_ptr(),
                    truncated_jpeg.len(),
                    &mut w,
                    null_mut()
                ),
                0
            );
            expect_eq!(
                ReadJpegDimensions(truncated_jpeg.as_ptr(), truncated_jpeg.len(), &mut w, &mut h),
                0
            );
        }
    }

    fn make_iccp_marker(seq: u8, count: u8, payload: &[u8]) -> Vec<u8> {
        let mut data = Vec::with_capacity(14 + payload.len());
        data.extend_from_slice(b"ICC_PROFILE\0");
        data.push(seq);
        data.push(count);
        data.extend_from_slice(payload);
        data
    }

    #[allow(unsafe_code)]
    fn payload_as_slice<'a>(payload: &'a MetadataPayload) -> &'a [u8] {
        if payload.bytes.is_null() || payload.size == 0 {
            &[]
        } else {
            // SAFETY: `payload` was populated by `store_iccp` / `MetadataPayload::copy_from`
            // with `payload.size` initialized bytes valid for reads while `payload` lives.
            unsafe { slice::from_raw_parts(payload.bytes, payload.size) }
        }
    }

    #[gtest]
    fn store_iccp_reassembles_out_of_order_segments() {
        let seg2 = make_iccp_marker(2, 3, b"-middle-");
        let seg3 = make_iccp_marker(3, 3, b"tail");
        let seg1 = make_iccp_marker(1, 3, b"head");
        let non_iccp = b"ICC_PROFILE\0\x01\x01".as_slice();
        let markers = [
            (JPEG_APP1 as u8, b"Exif\0\0abc".as_slice()),
            (JPEG_APP2 as u8, non_iccp),
            (JPEG_APP2 as u8, seg2.as_slice()),
            (JPEG_APP2 as u8, seg3.as_slice()),
            (JPEG_APP2 as u8, seg1.as_slice()),
        ];

        let mut iccp = MetadataPayload::default();
        expect_true!(store_iccp(markers, &mut iccp));
        expect_eq!(payload_as_slice(&iccp), b"head-middle-tail");
        // SAFETY: `iccp` was allocated via `libc::malloc` inside `store_iccp`.
        #[allow(unsafe_code)]
        unsafe {
            iccp.delete();
        }
    }

    #[gtest]
    fn store_iccp_rejects_corrupt_segment_metadata() {
        let mut iccp = MetadataPayload::default();

        let zero_seq = make_iccp_marker(0, 1, b"abc");
        expect_false!(store_iccp([(JPEG_APP2 as u8, zero_seq.as_slice())], &mut iccp));

        let zero_count = make_iccp_marker(1, 0, b"abc");
        expect_false!(store_iccp([(JPEG_APP2 as u8, zero_count.as_slice())], &mut iccp));

        let seg1 = make_iccp_marker(1, 2, b"a");
        let seg2_bad_count = make_iccp_marker(2, 3, b"b");
        expect_false!(store_iccp(
            [(JPEG_APP2 as u8, seg1.as_slice()), (JPEG_APP2 as u8, seg2_bad_count.as_slice())],
            &mut iccp
        ));

        let seg1_dup = make_iccp_marker(1, 2, b"c");
        expect_false!(store_iccp(
            [(JPEG_APP2 as u8, seg1.as_slice()), (JPEG_APP2 as u8, seg1_dup.as_slice())],
            &mut iccp
        ));

        let seg3_gap = make_iccp_marker(3, 2, b"d");
        expect_false!(store_iccp(
            [(JPEG_APP2 as u8, seg1.as_slice()), (JPEG_APP2 as u8, seg3_gap.as_slice())],
            &mut iccp
        ));

        expect_false!(store_iccp([(JPEG_APP2 as u8, seg1.as_slice())], &mut iccp));
        expect_true!(iccp.bytes.is_null());
    }

    #[gtest]
    fn store_iccp_rejects_256th_duplicate_segment() {
        let mut owned_markers: Vec<Vec<u8>> =
            (1u8..=255).map(|seq| make_iccp_marker(seq, 255, &[seq])).collect();
        owned_markers.push(make_iccp_marker(1, 255, b"dup"));
        let markers: Vec<(u8, &[u8])> =
            owned_markers.iter().map(|bytes| (JPEG_APP2 as u8, bytes.as_slice())).collect();

        let mut iccp = MetadataPayload::default();
        expect_false!(store_iccp(markers, &mut iccp));
        expect_true!(iccp.bytes.is_null());
    }

    #[gtest]
    fn extract_metadata_from_markers_populates_all_fields_and_ignores_duplicates() {
        let iccp_seg1 = make_iccp_marker(1, 1, b"icc-bytes");
        let markers = [
            (JPEG_APP1 as u8, b"Exif\0\0".as_slice()),
            (JPEG_APP1 as u8, b"Exif\0\0first-exif".as_slice()),
            (JPEG_APP1 as u8, b"Exif\0\0second-exif".as_slice()),
            (JPEG_APP1 as u8, b"http://ns.adobe.com/xap/1.0/\0first-xmp".as_slice()),
            (JPEG_APP1 as u8, b"http://ns.adobe.com/xap/1.0/\0second-xmp".as_slice()),
            (JPEG_APP2 as u8, iccp_seg1.as_slice()),
        ];

        let mut metadata = Metadata::default();
        expect_true!(extract_metadata_from_markers(markers, &mut metadata));
        expect_eq!(payload_as_slice(&metadata.exif), b"first-exif");
        expect_eq!(payload_as_slice(&metadata.xmp), b"first-xmp");
        expect_eq!(payload_as_slice(&metadata.iccp), b"icc-bytes");
        // SAFETY: All populated payloads in `metadata` were allocated by `libc::malloc`.
        #[allow(unsafe_code)]
        unsafe {
            metadata.free();
        }
    }

    #[gtest]
    #[allow(unsafe_code)]
    fn jpeg_marker_iter_walks_linked_list_and_normalizes_empty_nodes() {
        let mut empty_node = jpeg_marker_struct {
            next: null_mut(),
            marker: JPEG_APP2 as u8,
            original_length: 0,
            data_length: 0,
            data: null_mut(),
        };
        let mut app1_bytes = *b"Exif\0\0hi";
        let mut head_node = jpeg_marker_struct {
            next: &raw mut empty_node,
            marker: JPEG_APP1 as u8,
            original_length: app1_bytes.len() as c_uint,
            data_length: app1_bytes.len() as c_uint,
            data: app1_bytes.as_mut_ptr(),
        };
        // SAFETY: `jpeg_decompress_struct` is valid when zeroed.
        let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
        dinfo.marker_list = &raw mut head_node as jpeg_saved_marker_ptr;

        // SAFETY: `head_node` -> `empty_node` is a valid acyclic marker list with
        // initialized `app1_bytes` for the lifetime of `dinfo`.
        let collected: Vec<(u8, &[u8])> = unsafe { JpegMarkerIter::new(&dinfo) }.collect();
        expect_eq!(collected.len(), 2);
        expect_eq!(collected[0], (JPEG_APP1 as u8, b"Exif\0\0hi".as_slice()));
        expect_eq!(collected[1], (JPEG_APP2 as u8, b"".as_slice()));
    }
}
