// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Low-level API for VP8 decoder
//
// Author: Skal (pascal.massimino@gmail.com)

use crate::dec::vp8_dec_impl::vp8_init_io_internal;
use crate::dec::{VP8Decoder, WebPIDecoder};
use crate::webp::decode::{VP8StatusCode, WEBP_DECODER_ABI_VERSION};
use libc::{c_char, c_int, c_void, size_t};

//------------------------------------------------------------------------------
// Lower-level API
//
// These functions provide fine-grained control of the decoding process.
// The call flow should resemble:
//
//   VP8Io io;
//   VP8InitIo(&io);
//   io.data = data;
//   io.data_size = size;
//   /* customize io's functions (setup()/put()/teardown()) if needed. */
//
//   VP8Decoder* dec = vp8_new();
//   int ok = vp8_decode(dec, &io);
//   if (!ok) printf("Error: %s\n", vp8_status_message(dec));
//   vp8_delete(dec);
//   return ok;

// Input / Output
pub type VP8IoPutHook = Option<unsafe fn(io: *const VP8Io) -> c_int>;
pub type VP8IoSetupHook = Option<unsafe fn(io: *mut VP8Io) -> c_int>;
pub type VP8IoTeardownHook = Option<unsafe fn(io: *const VP8Io)>;

#[repr(C)]
#[derive(Clone, Default)]
pub struct VP8Io {
    /// set by vp8_get_headers()
    /// picture dimensions, in pixels (invariable).
    /// These are the original, uncropped dimensions.
    /// The actual area passed to put() is stored in mb_w / mb_h fields.
    pub width: c_int,
    /// picture dimensions, in pixels (invariable).
    /// These are the original, uncropped dimensions.
    /// The actual area passed to put() is stored in mb_w / mb_h fields.
    pub height: c_int,

    /// set before calling put()
    /// position of the current rows (in pixels)
    pub mb_y: c_int,
    /// number of columns in the sample
    pub mb_w: c_int,
    /// number of rows in the sample
    pub mb_h: c_int,
    /// rows to copy (in yuv420 format)
    pub y: *const u8,
    /// rows to copy (in yuv420 format)
    pub u: *const u8,
    /// rows to copy (in yuv420 format)
    pub v: *const u8,
    /// row stride for luma
    pub y_stride: c_int,
    /// row stride for chroma
    pub uv_stride: c_int,

    /// user data
    pub opaque: *mut c_void,

    /// called when fresh samples are available. Currently, samples are in
    /// YUV420 format, and can be up to width x 24 in size (depending on the
    /// in-loop filtering level, e.g.). Should return false in case of error
    /// or abort request. The actual size of the area to update is mb_w x mb_h
    /// in size, taking cropping into account.
    pub put: VP8IoPutHook,

    /// called just before starting to decode the blocks.
    /// Must return false in case of setup error, true otherwise. If false is
    /// returned, teardown() will NOT be called. But if the setup succeeded
    /// and true is returned, then teardown() will always be called afterward.
    pub setup: VP8IoSetupHook,

    /// Called just after block decoding is finished (or when an error occurred
    /// during put()). Is NOT called if setup() failed.
    pub teardown: VP8IoTeardownHook,

    /// this is a recommendation for the user-side yuv->rgb converter. This flag
    /// is set when calling setup() hook and can be overwritten by it. It then
    /// can be taken into consideration during the put() method.
    pub fancy_upsampling: c_int,

    /// Input buffer.
    pub data_size: size_t,
    /// Input buffer.
    pub data: *const u8,

    /// If true, in-loop filtering will not be performed even if present in the
    /// bitstream. Switching off filtering may speed up decoding at the expense
    /// of more visible blocking. Note that output will also be non-compliant
    /// with the VP8 specifications.
    pub bypass_filtering: c_int,

    /// Cropping parameters.
    pub use_cropping: c_int,
    /// Cropping parameters.
    pub crop_left: c_int,
    /// Cropping parameters.
    pub crop_right: c_int,
    /// Cropping parameters.
    pub crop_top: c_int,
    /// Cropping parameters.
    pub crop_bottom: c_int,

    /// Scaling parameters.
    pub use_scaling: c_int,
    /// Scaling parameters.
    pub scaled_width: c_int,
    /// Scaling parameters.
    pub scaled_height: c_int,

    /// If non NULL, pointer to the alpha data (if present) corresponding to the
    /// start of the current row (That is: it is pre-offset by mb_y and takes
    /// cropping into account).
    pub a: *const u8,
}

/// Must be called to make sure 'io' is initialized properly.
/// Returns false in case of version mismatch. Upon such failure, no other
/// decoding function should be called (vp8_decode, vp8_get_headers, ...)
///
/// # Safety
///
/// `io` must be either null or valid for writes of `size_of::<VP8Io>()` bytes
/// (it may point to uninitialized memory), properly aligned, and not aliased by
/// any other live reference. On success, `*io` is fully zero-initialized.
#[must_use]
#[inline(always)]
pub unsafe fn vp8_init_io(io: *mut VP8Io) -> c_int {
    // SAFETY: Caller guarantees that `io` is either null or valid for writes of
    // `size_of::<VP8Io>()` bytes, properly aligned, and not aliased by any
    // other live reference. `WEBP_DECODER_ABI_VERSION` is the expected decoder
    // ABI version constant.
    unsafe { vp8_init_io_internal(io, WEBP_DECODER_ABI_VERSION) }
}
