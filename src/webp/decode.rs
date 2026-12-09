// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!  Main decoding functions for WebP images.

use crate::dec::WebPIDecoder;
use libc::{c_int, size_t};
use std::ptr;

pub use crate::dec::{
    WebPDecode, WebPDecodeARGB, WebPDecodeARGBInto, WebPDecodeBGR, WebPDecodeBGRA,
    WebPDecodeBGRAInto, WebPDecodeBGRInto, WebPDecodeRGB, WebPDecodeRGBA, WebPDecodeRGBAInto,
    WebPDecodeRGBInto, WebPDecodeYUV, WebPDecodeYUVInto, WebPFreeDecBuffer, WebPGetDecoderVersion,
    WebPGetFeaturesInternal, WebPGetInfo, WebPIAppend, WebPIDecGetRGB, WebPIDecGetYUVA,
    WebPIDecode, WebPIDecodedArea, WebPIDelete, WebPINewDecoder, WebPINewRGB, WebPINewYUV,
    WebPINewYUVA, WebPIUpdate, WebPInitDecBufferInternal, WebPInitDecoderConfigInternal,
    WebPValidateDecoderConfig,
};

/// MAJOR(8b) + MINOR(8b).
pub const WEBP_DECODER_ABI_VERSION: c_int = 0x0210;

//------------------------------------------------------------------------------
// Output colorspaces and buffer

/// Colorspaces.
/// Note: the naming describes the byte-ordering of packed samples in memory.
/// For instance, MODE_BGRA relates to samples ordered as B,G,R,A,B,G,R,A,...
/// Non-capital names (e.g.:MODE_Argb) relates to pre-multiplied RGB channels.
/// RGBA-4444 and RGB-565 colorspaces are represented by following byte-order:
/// RGBA-4444: [r3 r2 r1 r0 g3 g2 g1 g0], [b3 b2 b1 b0 a3 a2 a1 a0], ...
/// RGB-565: [r4 r3 r2 r1 r0 g5 g4 g3], [g2 g1 g0 b4 b3 b2 b1 b0], ...
/// In the case WEBP_SWAP_16BITS_CSP is defined, the bytes are swapped for
/// these two modes:
/// RGBA-4444: [b3 b2 b1 b0 a3 a2 a1 a0], [r3 r2 r1 r0 g3 g2 g1 g0], ...
/// RGB-565: [g2 g1 g0 b4 b3 b2 b1 b0], [r4 r3 r2 r1 r0 g5 g4 g3], ...
#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Default)]
pub enum WebpCspMode {
    #[default]
    MODE_RGB = 0,
    MODE_RGBA = 1,
    MODE_BGR = 2,
    MODE_BGRA = 3,
    MODE_ARGB = 4,
    MODE_RGBA_4444 = 5,
    MODE_RGB_565 = 6,
    // RGB-premultiplied transparent modes (alpha value is preserved)
    MODE_rgbA = 7,
    MODE_bgrA = 8,
    MODE_Argb = 9,
    MODE_rgbA_4444 = 10,
    // YUV modes must come after RGB ones.
    MODE_YUV = 11,
    MODE_YUVA = 12, // yuv 4:2:0
    MODE_LAST = 13,
}

// Some useful macros:

/// Checks if `mode` is a pre-multiplied RGB mode.
#[inline(always)]
pub fn webp_is_premultiplied_mode(mode: WebpCspMode) -> bool {
    mode == WebpCspMode::MODE_rgbA
        || mode == WebpCspMode::MODE_bgrA
        || mode == WebpCspMode::MODE_Argb
        || mode == WebpCspMode::MODE_rgbA_4444
}

/// Checks if `mode` is an alpha mode.
#[inline(always)]
pub fn webp_is_alpha_mode(mode: WebpCspMode) -> bool {
    mode == WebpCspMode::MODE_RGBA
        || mode == WebpCspMode::MODE_BGRA
        || mode == WebpCspMode::MODE_ARGB
        || mode == WebpCspMode::MODE_RGBA_4444
        || mode == WebpCspMode::MODE_YUVA
        || webp_is_premultiplied_mode(mode)
}

/// Checks if `mode` is an RGB mode.
#[inline(always)]
pub fn webp_is_rgb_mode(mode: WebpCspMode) -> bool {
    (mode as u8) < (WebpCspMode::MODE_YUV as u8)
}

//------------------------------------------------------------------------------
// WebPDecBuffer: Generic structure for describing the output sample buffer.

/// view as RGBA
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WebPRGBABuffer {
    /// Pointer to RGBA samples.
    pub rgba: *mut u8,
    /// Stride in bytes from one scanline to the next.
    pub stride: c_int,
    /// Total size of the *rgba buffer.
    pub size: size_t,
}

/// View as YUVA.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WebPYUVABuffer {
    /// Pointer to luma, chroma U/V, alpha samples.
    pub y: *mut u8,
    pub u: *mut u8,
    pub v: *mut u8,
    pub a: *mut u8,
    /// Luma stride.
    pub y_stride: c_int,
    /// Chroma strides.
    pub u_stride: c_int,
    /// Chroma strides.
    pub v_stride: c_int,
    /// Alpha stride.
    pub a_stride: c_int,
    /// Luma plane size.
    pub y_size: size_t,
    /// Chroma planes size.
    pub u_size: size_t,
    /// Chroma planes size.
    pub v_size: size_t,
    /// Alpha-plane size.
    pub a_size: size_t,
}

/// Rust does not have unnamed unions, so we need a name for the following, which is used inside
/// WebPDecBuffer.
#[repr(C)]
#[derive(Copy, Clone)]
pub union BufferParams {
    pub rgba: WebPRGBABuffer,
    pub yuva: WebPYUVABuffer,
}

impl Default for BufferParams {
    fn default() -> Self {
        Self { yuva: WebPYUVABuffer::default() }
    }
}

/// Output buffer.
#[repr(C)]
#[derive(Default)]
pub struct WebPDecBuffer {
    /// Colorspace.
    pub colorspace: WebpCspMode,
    /// Dimensions.
    pub width: c_int,
    pub height: c_int,
    /// If non-zero, 'private_memory' pointer is not
    /// used. If value is '2' or more, the external
    /// memory is considered 'slow' and multiple
    /// read/write will be avoided.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub is_external_memory: c_int,
    /// Union of buffer parameters.
    pub u: BufferParams,
    /// padding for later use
    pad: [u32; 4],
    /// Internally allocated memory (only when
    /// is_external_memory is 0). Should not be used
    /// externally, but accessed via the buffer union.
    pub private_memory: *mut u8,
}

impl WebPDecBuffer {
    /// Field-by-field copy; the result aliases `private_memory`. Private, so only the two
    /// helpers below can use it.
    fn bitwise_copy(&self) -> Self {
        // No `..`: adding a field to `WebPDecBuffer` must fail to compile here.
        Self {
            colorspace: self.colorspace,
            width: self.width,
            height: self.height,
            is_external_memory: self.is_external_memory,
            u: self.u,
            pad: self.pad,
            private_memory: self.private_memory,
        }
    }

    /// Returns a view of the same pixels that never owns them (like `webp_copy_dec_buffer`).
    pub(crate) fn borrowed_copy(&self) -> Self {
        let mut copy = self.bitwise_copy();
        if !self.private_memory.is_null() {
            copy.is_external_memory = 1; // the copy doesn't own the memory
            copy.private_memory = ptr::null_mut();
        }
        copy
    }

    /// Moves the buffer and ownership of `private_memory` out of `self`, leaving `self` as a
    /// non-owning view (like `WebPGrabDecBuffer`).
    pub(crate) fn grab(&mut self) -> Self {
        let grabbed = self.bitwise_copy();
        if !self.private_memory.is_null() {
            self.is_external_memory = 1; // `self` relinquishes ownership
            self.private_memory = ptr::null_mut();
        }
        grabbed
    }
}

/// Initialize the structure as empty. Must be called before any other use.
/// Returns false in case of version mismatch
#[must_use]
#[inline(always)]
pub fn webp_init_dec_buffer(buffer: *mut WebPDecBuffer) -> c_int {
    unsafe { WebPInitDecBufferInternal(buffer, WEBP_DECODER_ABI_VERSION) }
}

//------------------------------------------------------------------------------
/// Enumeration of the status codes
#[must_use]
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum VP8StatusCode {
    #[default]
    Vp8StatusOk = 0,
    Vp8StatusOutOfMemory,
    Vp8StatusInvalidParam,
    Vp8StatusBitstreamError,
    Vp8StatusUnsupportedFeature,
    Vp8StatusSuspended,
    Vp8StatusUserAbort,
    Vp8StatusNotEnoughData,
}

//------------------------------------------------------------------------------
// Incremental decoding
//
// This API allows streamlined decoding of partial data.
// Picture can be incrementally decoded as data become available thanks to the
// WebPIDecoder object. This object can be left in a SUSPENDED state if the
// picture is only partially decoded, pending additional input.
// Code example:
/*
     WebPInitDecBuffer(&output_buffer);
     output_buffer.colorspace = mode;
     ...
     WebPIDecoder* idec = WebPINewDecoder(&output_buffer);
     while (additional_data_is_available) {
       // ... (get additional data in some new_data[] buffer)
       status = WebPIAppend(idec, new_data, new_data_size);
       if (status != VP8_STATUS_OK && status != VP8_STATUS_SUSPENDED) {
         break;    // an error occurred.
       }

       // The above call decodes the current available buffer.
       // Part of the image can now be refreshed by calling
       // WebPIDecGetRGB()/WebPIDecGetYUVA() etc.
     }
     WebPIDelete(idec);
*/

/// Deprecated alpha-less version of WebPIDecGetYUVA(): it will ignore the
/// alpha information (if present). Kept for backward compatibility.
#[must_use]
#[inline(always)]
pub fn webp_idec_get_yuv(
    idec: *const WebPIDecoder,
    last_y: *mut c_int,
    u: *mut *mut u8,
    v: *mut *mut u8,
    width: *mut c_int,
    height: *mut c_int,
    stride: *mut c_int,
    uv_stride: *mut c_int,
) -> *mut u8 {
    unsafe {
        WebPIDecGetYUVA(
            idec,
            last_y,
            u,
            v,
            ptr::null_mut(),
            width,
            height,
            stride,
            uv_stride,
            ptr::null_mut(),
        )
    }
}

//------------------------------------------------------------------------------
// Advanced decoding parametrization
//
//  Code sample for using the advanced decoding API
/*
     // A) Init a configuration object
     WebPDecoderConfig config;
     CHECK(WebPInitDecoderConfig(&config));

     // B) optional: retrieve the bitstream's features.
     CHECK(webp_get_features(data, data_size, &config.input) == VP8_STATUS_OK);

     // C) Adjust 'config', if needed
     config.options.no_fancy_upsampling = 1;
     config.output.colorspace = MODE_BGRA;
     // etc.

     // Note that you can also make config.output point to an externally
     // supplied memory buffer, provided it's big enough to store the decoded
     // picture. Otherwise, config.output will just be used to allocate memory
     // and store the decoded picture.

     // D) Decode!
     CHECK(WebPDecode(data, data_size, &config) == VP8_STATUS_OK);

     // E) Decoded image is now in config.output (and config.output.u.RGBA)

     // F) Reclaim memory allocated in config's object. It's safe to call
     // this function even if the memory is external and wasn't allocated
     // by WebPDecode().
     WebPFreeDecBuffer(&config.output);
*/

/// Features gathered from the bitstream.
/// Note: Boolean flags must remain `c_int` for drop-in C ABI compatibility.
#[repr(C)]
#[derive(Default)]
pub struct WebPBitstreamFeatures {
    /// Width in pixels, as read from the bitstream.
    pub width: c_int,
    /// Height in pixels, as read from the bitstream.
    pub height: c_int,
    /// True if the bitstream contains an alpha channel.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub has_alpha: c_int,
    /// True if the bitstream is an animation.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub has_animation: c_int,
    /// 0 = undefined (/mixed), 1 = lossy, 2 = lossless
    pub format: c_int,
    /// padding for later use
    pad: [u32; 5],
}

/// Retrieve features from the bitstream. The *features structure is filled
/// with information gathered from the bitstream.
/// Returns VP8_STATUS_OK when the features are successfully retrieved. Returns
/// VP8_STATUS_NOT_ENOUGH_DATA when more data is needed to retrieve the
/// features from headers. Returns error in other cases.
/// Note: The following chunk sequences (before the raw VP8/VP8L data) are
/// considered valid by this function:
/// RIFF + VP8(L)
/// RIFF + VP8X + (optional chunks) + VP8(L)
/// ALPH + VP8 <-- Not a valid WebP format: only allowed for internal purpose.
/// VP8(L)     <-- Not a valid WebP format: only allowed for internal purpose.
#[inline(always)]
pub fn webp_get_features(
    data: *const u8,
    data_size: size_t,
    features: *mut WebPBitstreamFeatures,
) -> VP8StatusCode {
    unsafe { WebPGetFeaturesInternal(data, data_size, features, WEBP_DECODER_ABI_VERSION) }
}

/// Decoding options.
/// Note: Boolean flags must remain `c_int` for drop-in C ABI compatibility.
#[repr(C)]
#[derive(Default)]
pub struct WebPDecoderOptions {
    /// if true, skip the in-loop filtering
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub bypass_filtering: c_int,
    /// if true, use faster pointwise upsampler
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub no_fancy_upsampling: c_int,
    /// if true, cropping is applied _first_
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub use_cropping: c_int,
    /// top-left position for cropping.
    /// Will be snapped to even values.
    pub crop_left: c_int,
    pub crop_top: c_int,
    /// dimension of the cropping area
    pub crop_width: c_int,
    pub crop_height: c_int,
    /// if true, scaling is applied _afterward_
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub use_scaling: c_int,
    /// final resolution. if one is 0, it is
    /// guessed from the other one to keep the
    /// original ratio.
    pub scaled_width: c_int,
    pub scaled_height: c_int,
    /// if true, use multi-threaded decoding
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub use_threads: c_int,
    /// dithering strength (0=Off, 100=full)
    pub dithering_strength: c_int,
    /// if true, flip output vertically
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub flip: c_int,
    /// alpha dithering strength in [0..100]
    pub alpha_dithering_strength: c_int,
    /// padding for later use
    pad: [u32; 5],
}

/// Main object storing the configuration for advanced decoding.
#[repr(C)]
#[derive(Default)]
pub struct WebPDecoderConfig {
    /// Immutable bitstream features (optional)
    pub input: WebPBitstreamFeatures,
    /// Output buffer (can point to external mem)
    pub output: WebPDecBuffer,
    /// Decoding options
    pub options: WebPDecoderOptions,
}

/// Initialize the configuration as empty. This function must always be
/// called first, unless webp_get_features() is to be called.
/// Returns false in case of mismatched version.
#[must_use]
#[inline(always)]
pub fn webp_init_decoder_config(config: *mut WebPDecoderConfig) -> c_int {
    unsafe { WebPInitDecoderConfigInternal(config, WEBP_DECODER_ABI_VERSION) }
}

// Compile-time static assertions for C ABI layout compatibility.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<WebPRGBABuffer>() == 24);
    assert!(std::mem::align_of::<WebPRGBABuffer>() == 8);
    assert!(core::mem::offset_of!(WebPRGBABuffer, rgba) == 0);
    assert!(core::mem::offset_of!(WebPRGBABuffer, stride) == 8);
    assert!(core::mem::offset_of!(WebPRGBABuffer, size) == 16);

    assert!(std::mem::size_of::<WebPYUVABuffer>() == 80);
    assert!(std::mem::align_of::<WebPYUVABuffer>() == 8);
    assert!(core::mem::offset_of!(WebPYUVABuffer, y) == 0);
    assert!(core::mem::offset_of!(WebPYUVABuffer, u) == 8);
    assert!(core::mem::offset_of!(WebPYUVABuffer, v) == 16);
    assert!(core::mem::offset_of!(WebPYUVABuffer, a) == 24);
    assert!(core::mem::offset_of!(WebPYUVABuffer, y_stride) == 32);
    assert!(core::mem::offset_of!(WebPYUVABuffer, u_stride) == 36);
    assert!(core::mem::offset_of!(WebPYUVABuffer, v_stride) == 40);
    assert!(core::mem::offset_of!(WebPYUVABuffer, a_stride) == 44);
    assert!(core::mem::offset_of!(WebPYUVABuffer, y_size) == 48);
    assert!(core::mem::offset_of!(WebPYUVABuffer, u_size) == 56);
    assert!(core::mem::offset_of!(WebPYUVABuffer, v_size) == 64);
    assert!(core::mem::offset_of!(WebPYUVABuffer, a_size) == 72);

    assert!(std::mem::size_of::<WebPDecBuffer>() == 120);
    assert!(std::mem::align_of::<WebPDecBuffer>() == 8);
    assert!(core::mem::offset_of!(WebPDecBuffer, colorspace) == 0);
    assert!(core::mem::offset_of!(WebPDecBuffer, width) == 4);
    assert!(core::mem::offset_of!(WebPDecBuffer, height) == 8);
    assert!(core::mem::offset_of!(WebPDecBuffer, is_external_memory) == 12);
    assert!(core::mem::offset_of!(WebPDecBuffer, u) == 16);
    assert!(core::mem::offset_of!(WebPDecBuffer, pad) == 96);
    assert!(core::mem::offset_of!(WebPDecBuffer, private_memory) == 112);

    assert!(std::mem::size_of::<WebPBitstreamFeatures>() == 40);
    assert!(std::mem::align_of::<WebPBitstreamFeatures>() == 4);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, width) == 0);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, height) == 4);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, has_alpha) == 8);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, has_animation) == 12);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, format) == 16);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, pad) == 20);

    assert!(std::mem::size_of::<WebPDecoderOptions>() == 76);
    assert!(std::mem::align_of::<WebPDecoderOptions>() == 4);
    assert!(core::mem::offset_of!(WebPDecoderOptions, bypass_filtering) == 0);
    assert!(core::mem::offset_of!(WebPDecoderOptions, no_fancy_upsampling) == 4);
    assert!(core::mem::offset_of!(WebPDecoderOptions, use_cropping) == 8);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_left) == 12);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_top) == 16);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_width) == 20);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_height) == 24);
    assert!(core::mem::offset_of!(WebPDecoderOptions, use_scaling) == 28);
    assert!(core::mem::offset_of!(WebPDecoderOptions, scaled_width) == 32);
    assert!(core::mem::offset_of!(WebPDecoderOptions, scaled_height) == 36);
    assert!(core::mem::offset_of!(WebPDecoderOptions, use_threads) == 40);
    assert!(core::mem::offset_of!(WebPDecoderOptions, dithering_strength) == 44);
    assert!(core::mem::offset_of!(WebPDecoderOptions, flip) == 48);
    assert!(core::mem::offset_of!(WebPDecoderOptions, alpha_dithering_strength) == 52);
    assert!(core::mem::offset_of!(WebPDecoderOptions, pad) == 56);

    assert!(std::mem::size_of::<WebPDecoderConfig>() == 240);
    assert!(std::mem::align_of::<WebPDecoderConfig>() == 8);
    assert!(core::mem::offset_of!(WebPDecoderConfig, input) == 0);
    assert!(core::mem::offset_of!(WebPDecoderConfig, output) == 40);
    assert!(core::mem::offset_of!(WebPDecoderConfig, options) == 160);
};

#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(std::mem::size_of::<WebPRGBABuffer>() == 12);
    assert!(std::mem::align_of::<WebPRGBABuffer>() == 4);
    assert!(core::mem::offset_of!(WebPRGBABuffer, rgba) == 0);
    assert!(core::mem::offset_of!(WebPRGBABuffer, stride) == 4);
    assert!(core::mem::offset_of!(WebPRGBABuffer, size) == 8);

    assert!(std::mem::size_of::<WebPYUVABuffer>() == 48);
    assert!(std::mem::align_of::<WebPYUVABuffer>() == 4);
    assert!(core::mem::offset_of!(WebPYUVABuffer, y) == 0);
    assert!(core::mem::offset_of!(WebPYUVABuffer, u) == 4);
    assert!(core::mem::offset_of!(WebPYUVABuffer, v) == 8);
    assert!(core::mem::offset_of!(WebPYUVABuffer, a) == 12);
    assert!(core::mem::offset_of!(WebPYUVABuffer, y_stride) == 16);
    assert!(core::mem::offset_of!(WebPYUVABuffer, u_stride) == 20);
    assert!(core::mem::offset_of!(WebPYUVABuffer, v_stride) == 24);
    assert!(core::mem::offset_of!(WebPYUVABuffer, a_stride) == 28);
    assert!(core::mem::offset_of!(WebPYUVABuffer, y_size) == 32);
    assert!(core::mem::offset_of!(WebPYUVABuffer, u_size) == 36);
    assert!(core::mem::offset_of!(WebPYUVABuffer, v_size) == 40);
    assert!(core::mem::offset_of!(WebPYUVABuffer, a_size) == 44);

    assert!(std::mem::size_of::<WebPDecBuffer>() == 84);
    assert!(std::mem::align_of::<WebPDecBuffer>() == 4);
    assert!(core::mem::offset_of!(WebPDecBuffer, colorspace) == 0);
    assert!(core::mem::offset_of!(WebPDecBuffer, width) == 4);
    assert!(core::mem::offset_of!(WebPDecBuffer, height) == 8);
    assert!(core::mem::offset_of!(WebPDecBuffer, is_external_memory) == 12);
    assert!(core::mem::offset_of!(WebPDecBuffer, u) == 16);
    assert!(core::mem::offset_of!(WebPDecBuffer, pad) == 64);
    assert!(core::mem::offset_of!(WebPDecBuffer, private_memory) == 80);

    assert!(std::mem::size_of::<WebPBitstreamFeatures>() == 40);
    assert!(std::mem::align_of::<WebPBitstreamFeatures>() == 4);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, width) == 0);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, height) == 4);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, has_alpha) == 8);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, has_animation) == 12);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, format) == 16);
    assert!(core::mem::offset_of!(WebPBitstreamFeatures, pad) == 20);

    assert!(std::mem::size_of::<WebPDecoderOptions>() == 76);
    assert!(std::mem::align_of::<WebPDecoderOptions>() == 4);
    assert!(core::mem::offset_of!(WebPDecoderOptions, bypass_filtering) == 0);
    assert!(core::mem::offset_of!(WebPDecoderOptions, no_fancy_upsampling) == 4);
    assert!(core::mem::offset_of!(WebPDecoderOptions, use_cropping) == 8);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_left) == 12);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_top) == 16);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_width) == 20);
    assert!(core::mem::offset_of!(WebPDecoderOptions, crop_height) == 24);
    assert!(core::mem::offset_of!(WebPDecoderOptions, use_scaling) == 28);
    assert!(core::mem::offset_of!(WebPDecoderOptions, scaled_width) == 32);
    assert!(core::mem::offset_of!(WebPDecoderOptions, scaled_height) == 36);
    assert!(core::mem::offset_of!(WebPDecoderOptions, use_threads) == 40);
    assert!(core::mem::offset_of!(WebPDecoderOptions, dithering_strength) == 44);
    assert!(core::mem::offset_of!(WebPDecoderOptions, flip) == 48);
    assert!(core::mem::offset_of!(WebPDecoderOptions, alpha_dithering_strength) == 52);
    assert!(core::mem::offset_of!(WebPDecoderOptions, pad) == 56);

    assert!(std::mem::size_of::<WebPDecoderConfig>() == 200);
    assert!(std::mem::align_of::<WebPDecoderConfig>() == 4);
    assert!(core::mem::offset_of!(WebPDecoderConfig, input) == 0);
    assert!(core::mem::offset_of!(WebPDecoderConfig, output) == 40);
    assert!(core::mem::offset_of!(WebPDecoderConfig, options) == 124);
};
