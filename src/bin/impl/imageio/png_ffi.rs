// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
//
// This file contains Rust FFI bindings and definitions adapted from
// libpng (<png.h> and <pngconf.h>).
// -----------------------------------------------------------------------------
//
//! FFI bindings and types for libpng.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

use libc::{c_char, c_double, c_int, c_void, size_t};

pub type LocalPngAllocSize = size_t;

#[repr(C)]
pub struct png_struct {
    _private: [u8; 0],
}
pub type png_structp = *mut png_struct;
pub type png_structpp = *mut *mut png_struct;
pub type png_const_structp = *const png_struct;

#[repr(C)]
pub struct png_info {
    _private: [u8; 0],
}
pub type png_infop = *mut png_info;
pub type png_infopp = *mut *mut png_info;
pub type png_const_infop = *const png_info;

pub type png_byte = u8;
pub type png_bytep = *mut u8;
pub type png_bytepp = *mut *mut u8;
pub type png_const_charp = *const c_char;
pub type png_charp = *mut c_char;
pub type png_voidp = *mut c_void;
pub type png_uint_32 = u32;

pub type png_error_ptr = Option<unsafe extern "C" fn(png_structp, png_const_charp)>;
pub type png_rw_ptr = Option<unsafe extern "C" fn(png_structp, png_bytep, size_t)>;
pub type png_malloc_ptr = Option<unsafe extern "C" fn(png_structp, LocalPngAllocSize) -> png_voidp>;
pub type png_free_ptr = Option<unsafe extern "C" fn(png_structp, png_voidp)>;
pub type png_longjmp_ptr = Option<unsafe extern "C" fn(*mut c_void, c_int) -> !>;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct png_text {
    pub compression: c_int,
    pub key: *mut c_char,
    pub text: *mut c_char,
    pub text_length: size_t,
    pub itxt_length: size_t,
    pub lang: *mut c_char,
    pub lang_key: *mut c_char,
}
pub type png_textp = *mut png_text;

pub const PNG_COLOR_TYPE_GRAY: c_int = 0;
pub const PNG_COLOR_TYPE_PALETTE: c_int = 3;
pub const PNG_COLOR_TYPE_RGB: c_int = 2;
pub const PNG_COLOR_TYPE_RGB_ALPHA: c_int = 6;
pub const PNG_COLOR_TYPE_GRAY_ALPHA: c_int = 4;

pub const PNG_INFO_tRNS: u32 = 0x0010;
pub const PNG_INFO_iCCP: u32 = 0x1000;
pub const PNG_INFO_eXIf: u32 = 0x10000;

pub const PNG_TEXT_COMPRESSION_NONE: c_int = -1;
pub const PNG_TEXT_COMPRESSION_ZTXT: c_int = 0;
pub const PNG_TEXT_COMPRESSION_zTXt: c_int = PNG_TEXT_COMPRESSION_ZTXT;
pub const PNG_ITXT_COMPRESSION_NONE: c_int = 1;
pub const PNG_ITXT_COMPRESSION_ZTXT: c_int = 2;
pub const PNG_ITXT_COMPRESSION_zTXt: c_int = PNG_ITXT_COMPRESSION_ZTXT;
pub const PNG_INTERLACE_NONE: c_int = 0;
pub const PNG_COMPRESSION_TYPE_DEFAULT: c_int = 0;
pub const PNG_FILTER_TYPE_DEFAULT: c_int = 0;
pub const PNG_LIBPNG_VER_STRING: *const c_char = c"1.6.43".as_ptr();

unsafe extern "C" {
    pub fn _setjmp(env: *mut c_void) -> c_int;
    pub fn longjmp(env: *mut c_void, val: c_int) -> !;
}

#[cfg(feature = "have_png")]
#[link(name = "png")]
unsafe extern "C" {
    pub fn png_sig_cmp(sig: png_bytep, start: size_t, num_to_check: size_t) -> c_int;
    pub fn png_longjmp(png_ptr: png_const_structp, val: c_int) -> !;
    pub fn png_get_header_ver(png_ptr: png_const_structp) -> *const c_char;
    pub fn png_create_read_struct_2(
        user_png_ver: png_const_charp,
        error_ptr: png_voidp,
        error_fn: png_error_ptr,
        warn_fn: png_error_ptr,
        mem_ptr: png_voidp,
        malloc_fn: png_malloc_ptr,
        free_fn: png_free_ptr,
    ) -> png_structp;
    pub fn png_set_longjmp_fn(
        png_ptr: png_structp,
        longjmp_fn: png_longjmp_ptr,
        jmp_buf_size: size_t,
    ) -> *mut c_void;
    pub fn png_set_error_fn(
        png_ptr: png_structp,
        error_ptr: png_voidp,
        error_fn: png_error_ptr,
        warn_fn: png_error_ptr,
    );
    pub fn png_create_info_struct(png_ptr: png_const_structp) -> png_infop;
    pub fn png_set_read_fn(png_ptr: png_structp, io_ptr: png_voidp, read_data_fn: png_rw_ptr);
    pub fn png_get_io_ptr(png_ptr: png_const_structp) -> png_voidp;
    pub fn png_read_info(png_ptr: png_structp, info_ptr: png_infop);
    pub fn png_get_IHDR(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        width: *mut png_uint_32,
        height: *mut png_uint_32,
        bit_depth: *mut c_int,
        color_type: *mut c_int,
        interlace_method: *mut c_int,
        compression_method: *mut c_int,
        filter_method: *mut c_int,
    ) -> png_uint_32;
    pub fn png_set_strip_16(png_ptr: png_structp);
    pub fn png_set_packing(png_ptr: png_structp);
    pub fn png_set_palette_to_rgb(png_ptr: png_structp);
    pub fn png_set_expand_gray_1_2_4_to_8(png_ptr: png_structp);
    pub fn png_set_gray_to_rgb(png_ptr: png_structp);
    pub fn png_get_valid(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        flag: png_uint_32,
    ) -> png_uint_32;
    pub fn png_set_tRNS_to_alpha(png_ptr: png_structp);
    pub fn png_get_sRGB(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        file_srgb_intent: *mut c_int,
    ) -> png_uint_32;
    pub fn png_get_gAMA(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        file_gamma: *mut c_double,
    ) -> png_uint_32;
    pub fn png_set_gamma(
        png_ptr: png_structp,
        screen_gamma: c_double,
        override_file_gamma: c_double,
    );
    pub fn png_set_strip_alpha(png_ptr: png_structp);
    pub fn png_set_interlace_handling(png_ptr: png_structp) -> c_int;
    pub fn png_read_update_info(png_ptr: png_structp, info_ptr: png_infop);
    pub fn png_get_channels(png_ptr: png_const_structp, info_ptr: png_const_infop) -> png_byte;
    pub fn png_read_rows(
        png_ptr: png_structp,
        row: png_bytepp,
        display_row: png_bytepp,
        num_rows: png_uint_32,
    );
    pub fn png_read_end(png_ptr: png_structp, info_ptr: png_infop);
    pub fn png_destroy_read_struct(
        png_ptr_ptr: png_structpp,
        info_ptr_ptr: png_infopp,
        end_info_ptr_ptr: png_infopp,
    );
    pub fn png_error(png_ptr: png_const_structp, error_message: png_const_charp) -> !;
    pub fn png_get_text(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        text_ptr: *mut png_textp,
        num_text: *mut c_int,
    ) -> png_uint_32;
    pub fn png_get_eXIf_1(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        num_exif: *mut png_uint_32,
        exif: *mut png_bytep,
    ) -> png_uint_32;
    pub fn png_get_iCCP(
        png_ptr: png_const_structp,
        info_ptr: png_const_infop,
        name: *mut png_charp,
        compression_type: *mut c_int,
        profile: *mut png_bytep,
        proflen: *mut png_uint_32,
    ) -> png_uint_32;
    pub fn png_get_chunk_malloc_max(png_ptr: png_const_structp) -> size_t;
    pub fn png_set_chunk_malloc_max(png_ptr: png_structp, user_chunk_malloc_max: size_t);
    pub fn png_create_write_struct(
        user_png_ver: png_const_charp,
        error_ptr: png_voidp,
        error_fn: png_error_ptr,
        warn_fn: png_error_ptr,
    ) -> png_structp;
    pub fn png_destroy_write_struct(png_ptr_ptr: png_structpp, info_ptr_ptr: png_infopp);
    pub fn png_init_io(png_ptr: png_structp, fp: *mut libc::FILE);
    pub fn png_set_IHDR(
        png_ptr: png_structp,
        info_ptr: png_infop,
        width: png_uint_32,
        height: png_uint_32,
        bit_depth: c_int,
        color_type: c_int,
        interlace_method: c_int,
        compression_method: c_int,
        filter_method: c_int,
    );
    pub fn png_write_info(png_ptr: png_structp, info_ptr: png_const_infop);
    pub fn png_write_rows(png_ptr: png_structp, row: png_bytepp, num_rows: png_uint_32);
    pub fn png_write_end(png_ptr: png_structp, info_ptr: png_infop);
}

// C forwarders defined in imageio/png_cfi_shims.c. Pass these to libpng
// instead of the Rust callbacks: libpng's Universal CFI checks trap on a Rust
// callee, because rustc does not emit the type hash they look for.
// TODO(b/586036867): Remove once rustc emits the type hashes.
//
// SAFETY: imageio/png_cfi_shims.c defines each of these symbols with C linkage
// and the signature declared here. `LocalPngAllocSize` and `size_t` stand for
// libpng's `png_alloc_size_t` and `png_size_t`, which are both `size_t`, and
// `*mut c_void` stands for `void*`.
#[cfg(feature = "have_png")]
unsafe extern "C" {
    pub fn ImgIoPngDecErrorShim(png: png_structp, error: png_const_charp);
    pub fn ImgIoPngDecErrorSilentShim(png: png_structp, error: png_const_charp);
    pub fn ImgIoPngDecWarningSilentShim(png: png_structp, warning: png_const_charp);
    pub fn ImgIoPngDecMallocShim(png: png_structp, size: LocalPngAllocSize) -> png_voidp;
    pub fn ImgIoPngDecFreeShim(png: png_structp, ptr: png_voidp);
    pub fn ImgIoPngDecReadShim(png: png_structp, data: png_bytep, length: size_t);
    pub fn ImgIoPngEncErrorShim(png: png_structp, error: png_const_charp);
    pub fn ImgIoPngJmpBuf(png: png_structp) -> *mut c_void;
}

/// Returns the `jmp_buf` of `png`, like libpng's `png_jmpbuf()` macro.
///
/// # Safety
///
/// The caller must ensure that `png` is non-null and points to a `png_struct`
/// that libpng created and has not yet destroyed. The returned pointer is only
/// valid until that `png_struct` is destroyed.
#[cfg(feature = "have_png")]
#[inline(always)]
pub unsafe fn png_jmpbuf(png: png_structp) -> *mut c_void {
    // SAFETY: `ImgIoPngJmpBuf` expands libpng's `png_jmpbuf()` macro on `png`,
    // which requires a live `png_struct`. The caller guarantees one, per this
    // function's `# Safety` section.
    unsafe { ImgIoPngJmpBuf(png) }
}
