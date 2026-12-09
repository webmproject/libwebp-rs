// Copyright 2026 Google LLC
// Copyright (C) 1991-1998, Thomas G. Lane.
// Copyright (C) 1999, Ken Murchison.
// Copyright (C) 2009-2024, D. R. Commander.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
//
// This file contains Rust FFI bindings and definitions adapted from
// libjpeg-turbo (<jpeglib.h> and <jerror.h>).
// -----------------------------------------------------------------------------
//
//! FFI bindings and types for libjpeg.

use libc::{c_char, c_int, c_long, c_uint, c_void, size_t, uint8_t};
use std::mem;

pub const JPEG_LIB_VERSION: c_int = 62;

pub const JPEG_APP0: c_int = 0xE0;
pub const JPEG_APP1: c_int = JPEG_APP0 + 1;
pub const JPEG_APP2: c_int = JPEG_APP0 + 2;
pub const JCS_RGB: c_int = 2;
pub const TRUE: c_int = 1;
pub const FALSE: c_int = 0;

pub const JERR_FILE_READ: c_int = 36;
#[cfg_attr(fuzzing, allow(dead_code))]
pub const JERR_INPUT_EOF: c_int = 43;

/// Maximum string parameter length in [`jpeg_error_mgr::msg_parm`].
pub const JMSG_STR_PARM_MAX: usize = 80;

/// Maximum number of components in a single JPEG scan (`MAX_COMPS_IN_SCAN`).
pub const MAX_COMPS_IN_SCAN: usize = 4;

/// Maximum number of DCT blocks per MCU (`D_MAX_BLOCKS_IN_MCU`).
pub const D_MAX_BLOCKS_IN_MCU: usize = 10;

/// Parameter payload union in [`jpeg_error_mgr`], matching `<jpeglib.h>`.
#[repr(C)]
#[derive(Copy, Clone)]
pub union jpeg_msg_parm {
    /// Integer message arguments.
    pub i: [c_int; 8],
    /// String message argument.
    pub s: [c_char; JMSG_STR_PARM_MAX],
}

#[repr(C)]
pub struct jpeg_error_mgr {
    pub error_exit: Option<unsafe extern "C" fn(cinfo: j_common_ptr)>,
    pub emit_message: Option<unsafe extern "C" fn(cinfo: j_common_ptr, msg_level: c_int)>,
    pub output_message: Option<unsafe extern "C" fn(cinfo: j_common_ptr)>,
    pub format_message: Option<unsafe extern "C" fn(cinfo: j_common_ptr, buffer: *mut c_char)>,
    pub reset_error_mgr: Option<unsafe extern "C" fn(cinfo: j_common_ptr)>,
    pub msg_code: c_int,
    pub msg_parm: jpeg_msg_parm,
    pub trace_level: c_int,
    pub num_warnings: c_long,
    pub jpeg_message_table: *const *const c_char,
    pub last_jpeg_message: c_int,
    pub addon_message_table: *const *const c_char,
    pub first_addon_message: c_int,
    pub last_addon_message: c_int,
}

#[repr(C)]
pub struct jpeg_memory_mgr {
    _unused: [u8; 0],
}

#[repr(C)]
pub struct jpeg_progress_mgr {
    _unused: [u8; 0],
}

pub type j_common_ptr = *mut jpeg_common_struct;
pub type j_decompress_ptr = *mut jpeg_decompress_struct;

#[repr(C)]
pub struct jpeg_common_struct {
    pub err: *mut jpeg_error_mgr,
    pub mem: *mut jpeg_memory_mgr,
    pub progress: *mut jpeg_progress_mgr,
    pub client_data: *mut c_void,
    pub is_decompressor: c_int,
    pub global_state: c_int,
}

#[repr(C)]
#[derive(Default)]
pub struct jpeg_source_mgr {
    pub next_input_byte: *const uint8_t,
    pub bytes_in_buffer: size_t,
    pub init_source: Option<unsafe extern "C" fn(cinfo: j_decompress_ptr)>,
    pub fill_input_buffer: Option<unsafe extern "C" fn(cinfo: j_decompress_ptr) -> c_int>,
    pub skip_input_data: Option<unsafe extern "C" fn(cinfo: j_decompress_ptr, num_bytes: c_long)>,
    pub resync_to_restart:
        Option<unsafe extern "C" fn(cinfo: j_decompress_ptr, desired: c_int) -> c_int>,
    pub term_source: Option<unsafe extern "C" fn(cinfo: j_decompress_ptr)>,
}

#[repr(C)]
pub struct jpeg_marker_struct {
    pub next: *mut jpeg_marker_struct,
    pub marker: uint8_t,
    pub original_length: c_uint,
    pub data_length: c_uint,
    pub data: *mut uint8_t,
}

pub type jpeg_saved_marker_ptr = *mut jpeg_marker_struct;

#[repr(C)]
pub struct jpeg_decompress_struct {
    pub err: *mut jpeg_error_mgr,
    pub mem: *mut jpeg_memory_mgr,
    pub progress: *mut jpeg_progress_mgr,
    pub client_data: *mut c_void,
    pub is_decompressor: c_int,
    pub global_state: c_int,

    pub src: *mut jpeg_source_mgr,

    pub image_width: c_uint,
    pub image_height: c_uint,
    pub num_components: c_int,
    pub jpeg_color_space: c_int,
    pub out_color_space: c_int,
    pub scale_num: c_uint,
    pub scale_denom: c_uint,
    pub output_gamma: f64,
    pub buffered_image: c_int,
    pub raw_data_out: c_int,
    pub dct_method: c_int,
    pub do_fancy_upsampling: c_int,
    pub do_block_smoothing: c_int,
    pub quantize_colors: c_int,
    pub dither_mode: c_int,
    pub two_pass_quantize: c_int,
    pub desired_number_of_colors: c_int,
    pub enable_1pass_quant: c_int,
    pub enable_external_quant: c_int,
    pub enable_2pass_quant: c_int,

    pub output_width: c_uint,
    pub output_height: c_uint,
    pub out_color_components: c_int,
    pub output_components: c_int,
    pub rec_outbuf_height: c_int,
    pub actual_number_of_colors: c_int,
    pub colormap: *mut *mut uint8_t,
    pub output_scanline: c_uint,
    pub input_scan_number: c_int,
    pub input_iMCU_row: c_uint,
    pub output_scan_number: c_int,
    pub output_iMCU_row: c_uint,

    pub coef_bits: *mut c_void,
    pub quant_tbl_ptrs: [*mut c_void; 4],
    pub dc_huff_tbl_ptrs: [*mut c_void; 4],
    pub ac_huff_tbl_ptrs: [*mut c_void; 4],
    pub data_precision: c_int,
    pub comp_info: *mut c_void,
    pub progressive_mode: c_int,
    pub arith_code: c_int,
    pub arith_dc_L: [uint8_t; 16],
    pub arith_dc_U: [uint8_t; 16],
    pub arith_ac_K: [uint8_t; 16],
    pub restart_interval: c_uint,
    pub saw_JFIF_marker: c_int,
    pub JFIF_major_version: uint8_t,
    pub JFIF_minor_version: uint8_t,
    pub density_unit: uint8_t,
    pub X_density: u16,
    pub Y_density: u16,
    pub saw_Adobe_marker: c_int,
    pub Adobe_transform: uint8_t,
    pub CCIR601_sampling: c_int,
    pub marker_list: jpeg_saved_marker_ptr,
    pub max_h_samp_factor: c_int,
    pub max_v_samp_factor: c_int,
    pub min_DCT_scaled_size: c_int,
    pub total_iMCU_rows: c_uint,
    pub sample_range_limit: *mut uint8_t,
    pub comps_in_scan: c_int,
    pub cur_comp_info: [*mut c_void; MAX_COMPS_IN_SCAN],
    pub MCUs_per_row: c_uint,
    pub MCU_rows_in_scan: c_uint,
    pub blocks_in_MCU: c_int,
    pub MCU_membership: [c_int; D_MAX_BLOCKS_IN_MCU],
    pub Ss: c_int,
    pub Se: c_int,
    pub Ah: c_int,
    pub Al: c_int,
    pub unread_marker: c_int,
    pub master: *mut c_void,
    pub main: *mut c_void,
    pub coef: *mut c_void,
    pub post: *mut c_void,
    pub inputctl: *mut c_void,
    pub marker: *mut c_void,
    pub entropy: *mut c_void,
    pub idct: *mut c_void,
    pub upsample: *mut c_void,
    pub cconvert: *mut c_void,
    pub cquantize: *mut c_void,
}

/// Initializes a [`jpeg_decompress_struct`] via `ImgIoJpegCreateDecompress`.
///
/// # Safety
///
/// The caller must ensure all of the following for the duration of the call:
/// - `cinfo` is non-null, properly aligned, points to a live, initialized
///   `jpeg_decompress_struct` (including initialized `err` and `client_data`,
///   or zero-initialized bytes, since `jpeg_CreateDecompress` reads both before
///   zeroing `*cinfo`), and is exclusively accessible with no aliasing
///   references or concurrent access.
/// - `(*cinfo).err` points to a live [`jpeg_error_mgr`] allocated by
///   [`ImgIoJpegErrorMgrCreate`] (not yet freed via
///   [`ImgIoJpegErrorMgrDestroy`]), exclusively accessible with no aliasing
///   references, concurrent access, or active nested `setjmp` on it.
#[cfg(feature = "have_jpeg")]
#[inline(always)]
pub unsafe fn jpeg_create_decompress(cinfo: j_decompress_ptr) -> c_int {
    // SAFETY: Per the `# Safety` contract above, `cinfo` and `(*cinfo).err`
    // are live, initialized, and exclusively accessible for the duration of
    // the call without nested `setjmp`; `JPEG_LIB_VERSION == 62` and
    // `mem::size_of::<jpeg_decompress_struct>()` match `<jpeglib.h>`'s
    // `struct jpeg_decompress_struct` on the active target.
    unsafe {
        ImgIoJpegCreateDecompress(
            cinfo,
            JPEG_LIB_VERSION,
            mem::size_of::<jpeg_decompress_struct>() as size_t,
        )
    }
}

#[cfg(feature = "have_jpeg")]
#[link(name = "jpeg")]
unsafe extern "C" {
    pub fn jpeg_destroy_decompress(cinfo: j_decompress_ptr);
    pub fn jpeg_resync_to_restart(cinfo: j_decompress_ptr, desired: c_int) -> c_int;
}

// C forwarders and setjmp/longjmp error wrappers defined in imageio/jpeg_cfi_shims.c.
// Pass the callback forwarders to libjpeg instead of Rust callbacks because
// libjpeg's Universal CFI checks trap on a Rust callee (rustc does not emit
// the type hash), and keep setjmp/longjmp strictly in C frames.
// TODO(b/586036867): Remove callback forwarders once rustc emits type hashes.
//
// SAFETY: imageio/jpeg_cfi_shims.c defines each of these symbols with C linkage
// and the signature declared here. libjpeg's `boolean` is declared as `c_int`,
// as in `fill_input_buffer` above.
#[cfg(feature = "have_jpeg")]
unsafe extern "C" {
    pub fn ImgIoJpegContextInitShim(cinfo: j_decompress_ptr);
    pub fn ImgIoJpegContextFillShim(cinfo: j_decompress_ptr) -> c_int;
    pub fn ImgIoJpegContextSkipShim(cinfo: j_decompress_ptr, num_bytes: c_long);
    pub fn ImgIoJpegContextTermShim(cinfo: j_decompress_ptr);
    pub fn ImgIoJpegErrorMgrCreate(silent: c_int) -> *mut jpeg_error_mgr;
    pub fn ImgIoJpegErrorMgrDestroy(err: *mut jpeg_error_mgr);
    pub fn ImgIoJpegCreateDecompress(
        dinfo: j_decompress_ptr,
        version: c_int,
        structsize: size_t,
    ) -> c_int;
    pub fn ImgIoJpegSaveMarkers(
        dinfo: j_decompress_ptr,
        marker_code: c_int,
        length_limit: c_uint,
    ) -> c_int;
    pub fn ImgIoJpegReadHeader(dinfo: j_decompress_ptr, require_image: c_int) -> c_int;
    pub fn ImgIoJpegStartDecompress(dinfo: j_decompress_ptr) -> c_int;
    pub fn ImgIoJpegReadScanlines(
        dinfo: j_decompress_ptr,
        scanlines: *mut *mut uint8_t,
        max_lines: c_uint,
        lines_read: *mut c_uint,
    ) -> c_int;
    pub fn ImgIoJpegFinishDecompress(dinfo: j_decompress_ptr) -> c_int;
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn msg_parm_union_matches_c_abi_size_and_alignment() {
        expect_eq!(mem::size_of::<jpeg_msg_parm>(), JMSG_STR_PARM_MAX);
        expect_eq!(mem::align_of::<jpeg_msg_parm>(), mem::align_of::<c_int>());
        expect_eq!(
            mem::offset_of!(jpeg_error_mgr, trace_level),
            mem::offset_of!(jpeg_error_mgr, msg_parm) + JMSG_STR_PARM_MAX
        );
    }

    #[gtest]
    fn jpeg_decompress_struct_tail_layout_matches_c_fields() {
        let ptr_size = mem::size_of::<*mut c_void>();
        let ptr_align = mem::align_of::<*mut c_void>();
        let int_size = mem::size_of::<c_int>();

        expect_eq!(
            mem::offset_of!(jpeg_decompress_struct, progressive_mode),
            mem::offset_of!(jpeg_decompress_struct, comp_info) + ptr_size
        );
        #[cfg(target_pointer_width = "64")]
        {
            expect_eq!(mem::offset_of!(jpeg_decompress_struct, CCIR601_sampling), 392);
            expect_eq!(mem::offset_of!(jpeg_decompress_struct, marker_list), 400);
            expect_eq!(mem::size_of::<jpeg_decompress_struct>(), 632);
        }
        #[cfg(target_pointer_width = "32")]
        {
            expect_eq!(mem::offset_of!(jpeg_decompress_struct, CCIR601_sampling), 300);
            expect_eq!(mem::offset_of!(jpeg_decompress_struct, marker_list), 304);
            expect_eq!(mem::size_of::<jpeg_decompress_struct>(), 464);
        }

        let marker_end = mem::offset_of!(jpeg_decompress_struct, marker_list) + ptr_size;
        expect_eq!(mem::offset_of!(jpeg_decompress_struct, max_h_samp_factor), marker_end);
        expect_eq!(
            mem::offset_of!(jpeg_decompress_struct, sample_range_limit),
            marker_end + 4 * int_size
        );
        let after_range_limit =
            mem::offset_of!(jpeg_decompress_struct, sample_range_limit) + ptr_size;
        expect_eq!(mem::offset_of!(jpeg_decompress_struct, comps_in_scan), after_range_limit);
        let expected_cur_comp_info = (after_range_limit + int_size).next_multiple_of(ptr_align);
        expect_eq!(mem::offset_of!(jpeg_decompress_struct, cur_comp_info), expected_cur_comp_info);
        expect_eq!(
            mem::offset_of!(jpeg_decompress_struct, master),
            mem::offset_of!(jpeg_decompress_struct, unread_marker) + int_size
        );
        expect_eq!(
            mem::size_of::<jpeg_decompress_struct>(),
            mem::offset_of!(jpeg_decompress_struct, cquantize) + ptr_size
        );
    }

    #[cfg(feature = "have_jpeg")]
    #[gtest]
    fn jpeg_create_decompress_accepts_target_struct_size_and_populates_subobjects() -> Result<()> {
        // SAFETY: `ImgIoJpegErrorMgrCreate(1)` allocates a zero-initialized `jpeg_error_mgr`
        // backed by `ImgIoJpegErrorMgr` with silent output message enabled.
        let err = unsafe { ImgIoJpegErrorMgrCreate(1) };
        verify_false!(err.is_null())?;

        // SAFETY: `jpeg_decompress_struct` contains only C primitives, pointers, and byte
        // arrays for which all-zero bytes is valid.
        let mut dinfo: jpeg_decompress_struct = unsafe { mem::zeroed() };
        dinfo.err = err;

        // SAFETY: `&raw mut dinfo` is valid and `dinfo.err` was returned by
        // `ImgIoJpegErrorMgrCreate`.
        let ok = unsafe { jpeg_create_decompress(&raw mut dinfo) };
        expect_eq!(ok, 1);
        expect_false!(dinfo.mem.is_null());
        expect_false!(dinfo.inputctl.is_null());
        expect_false!(dinfo.marker.is_null());

        // SAFETY: `dinfo` was initialized by `jpeg_create_decompress` and `err` outlives
        // `jpeg_destroy_decompress`.
        unsafe {
            jpeg_destroy_decompress(&raw mut dinfo);
            ImgIoJpegErrorMgrDestroy(err);
        }
        Ok(())
    }
}
