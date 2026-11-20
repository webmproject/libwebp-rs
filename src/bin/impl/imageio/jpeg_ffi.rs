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
pub const JERR_INPUT_EOF: c_int = 43;

#[repr(C)]
pub struct jpeg_error_mgr {
    pub error_exit: Option<unsafe extern "C" fn(cinfo: j_common_ptr)>,
    pub emit_message: Option<unsafe extern "C" fn(cinfo: j_common_ptr, msg_level: c_int)>,
    pub output_message: Option<unsafe extern "C" fn(cinfo: j_common_ptr)>,
    pub format_message: Option<unsafe extern "C" fn(cinfo: j_common_ptr, buffer: *mut c_char)>,
    pub reset_error_mgr: Option<unsafe extern "C" fn(cinfo: j_common_ptr)>,
    pub msg_code: c_int,
    pub msg_parm: [u8; 80],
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
    pub is_baseline: c_int,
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
    pub _opaque_tail: [u8; 224],
}

#[cfg(feature = "have_jpeg")]
#[inline(always)]
pub unsafe fn jpeg_create_decompress(cinfo: j_decompress_ptr) {
    unsafe {
        jpeg_CreateDecompress(
            cinfo,
            JPEG_LIB_VERSION,
            mem::size_of::<jpeg_decompress_struct>() as size_t,
        );
    }
}

unsafe extern "C" {
    pub fn _setjmp(env: *mut c_void) -> c_int;
    pub fn longjmp(env: *mut c_void, val: c_int) -> !;
}

#[cfg(feature = "have_jpeg")]
#[link(name = "jpeg")]
unsafe extern "C" {
    pub fn jpeg_std_error(err: *mut jpeg_error_mgr) -> *mut jpeg_error_mgr;
    pub fn jpeg_CreateDecompress(cinfo: j_decompress_ptr, version: c_int, structsize: size_t);
    pub fn jpeg_destroy_decompress(cinfo: j_decompress_ptr);
    pub fn jpeg_read_header(cinfo: j_decompress_ptr, require_image: c_int) -> c_int;
    pub fn jpeg_start_decompress(cinfo: j_decompress_ptr) -> c_int;
    pub fn jpeg_read_scanlines(
        cinfo: j_decompress_ptr,
        scanlines: *mut *mut uint8_t,
        max_lines: c_uint,
    ) -> c_uint;
    pub fn jpeg_finish_decompress(cinfo: j_decompress_ptr) -> c_int;
    pub fn jpeg_save_markers(cinfo: j_decompress_ptr, marker: c_int, length_limit: c_uint);
    pub fn jpeg_resync_to_restart(cinfo: j_decompress_ptr, desired: c_int) -> c_int;
}
