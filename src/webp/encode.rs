// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   WebP encoder: main interface

use libc::{c_float, c_int, c_void, size_t};

pub use crate::enc::{
    WebPBlendAlpha, WebPCleanupTransparentArea, WebPConfigInitInternal, WebPConfigLosslessPreset,
    WebPEncode, WebPEncodeLosslessRGB, WebPEncodeLosslessRGBA, WebPEncodeRGB, WebPEncodeRGBA,
    WebPGetEncoderVersion, WebPMemoryWrite, WebPMemoryWriterClear, WebPMemoryWriterInit,
    WebPPictureAlloc, WebPPictureCopy, WebPPictureCrop, WebPPictureDistortion, WebPPictureFree,
    WebPPictureHasTransparency, WebPPictureImportRGB, WebPPictureImportRGBA, WebPPictureImportRGBX,
    WebPPictureInitInternal, WebPPictureIsView, WebPPictureRescale, WebPPictureView,
    WebPPlaneDistortion, WebPValidateConfig,
};
#[cfg(not(feature = "webp_reduce_csp"))]
pub use crate::enc::{
    WebPEncodeBGR, WebPEncodeBGRA, WebPEncodeLosslessBGR, WebPEncodeLosslessBGRA,
};

/// MAJOR(8b) + MINOR(8b).
pub const WEBP_ENCODER_ABI_VERSION: c_int = 0x0210;

//------------------------------------------------------------------------------
// Coding parameters

/// Image characteristics hint for the underlying encoder.
#[repr(C)]
#[derive(Debug, Default, Eq, PartialEq, PartialOrd)]
pub enum WebPImageHint {
    /// default preset.
    #[default]
    WebPHintDefault,
    /// digital picture, like portrait, inner shot
    WebPHintPicture,
    /// outdoor photograph, with natural lighting
    WebPHintPhoto,
    /// Discrete tone image (graph, map-tile etc).
    WebPHintGraph,
    WebPHintLast,
}

/// Compression parameters.
/// Note: Boolean flags must remain `c_int` for drop-in C ABI compatibility.
#[repr(C)]
#[derive(Debug, Default, PartialEq)]
pub struct WebPConfig {
    /// Lossless encoding (0=lossy(default), 1=lossless).
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub lossless: c_int,
    /// between 0 and 100. For lossy, 0 gives the smallest
    /// size and 100 the largest. For lossless, this
    /// parameter is the amount of effort put into the
    /// compression: 0 is the fastest but gives larger
    /// files compared to the slowest, but best, 100.
    pub quality: c_float,
    /// quality/speed trade-off (0=fast, 6=slower-better)
    pub method: c_int,
    /// Hint for image type (lossless only for now).
    pub image_hint: WebPImageHint,
    /// if non-zero, set the desired target size in bytes.
    /// Takes precedence over the 'compression' parameter.
    pub target_size: c_int,
    /// if non-zero, specifies the minimal distortion to
    /// try to achieve. Takes precedence over target_size.
    pub target_psnr: c_float,
    /// maximum number of segments to use, in [1..4]
    pub segments: c_int,
    /// Spatial Noise Shaping. 0=off, 100=maximum.
    pub sns_strength: c_int,
    /// range: [0 = off .. 100 = strongest]
    pub filter_strength: c_int,
    /// range: [0 = off .. 7 = least sharp]
    pub filter_sharpness: c_int,
    /// filtering type: 0 = simple, 1 = strong (only used
    /// if filter_strength > 0 or autofilter > 0)
    pub filter_type: c_int,
    /// Auto adjust filter's strength [0 = off, 1 = on].
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub autofilter: c_int,
    /// Algorithm for encoding the alpha plane (0 = none,
    /// 1 = compressed with WebP lossless). Default is 1.
    pub alpha_compression: c_int,
    /// Predictive filtering method for alpha plane.
    ///  0: none, 1: fast, 2: best. Default if 1.
    pub alpha_filtering: c_int,
    /// Between 0 (smallest size) and 100 (lossless).
    /// Default is 100.
    pub alpha_quality: c_int,
    /// number of entropy-analysis passes (in [1..10]).
    pub pass: c_int,

    /// if true, export the compressed picture back.
    /// In-loop filtering is not applied.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub show_compressed: c_int,
    /// preprocessing filter:
    /// 0=none, 1=segment-smooth, 2=pseudo-random dithering
    pub preprocessing: c_int,
    /// log2(number of token partitions) in [0..3]. Default
    /// is set to 0 for easier progressive decoding.
    pub partitions: c_int,
    /// quality degradation allowed to fit the 512k limit
    /// on prediction modes coding (0: no degradation,
    /// 100: maximum possible degradation).
    pub partition_limit: c_int,
    /// If true, compression parameters will be remapped
    /// to better match the expected output size from
    /// JPEG compression. Generally, the output size will
    /// be similar but the degradation will be lower.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub emulate_jpeg_size: c_int,
    /// If non-zero, try and use multi-threaded encoding.
    pub thread_level: c_int,
    /// If set, reduce memory usage (but increase CPU use).
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub low_memory: c_int,

    /// Near lossless encoding [0 = max loss .. 100 = off
    /// (default)].
    pub near_lossless: c_int,
    /// if non-zero, preserve the exact RGB values under
    /// transparent area. Otherwise, discard this invisible
    /// RGB information for better compression. The default
    /// value is 0.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub exact: c_int,
    /// reserved
    pub use_delta_palette: c_int,
    /// if needed, use sharp (and slow) RGB->YUV conversion.
    /// Note: Must remain `c_int` for drop-in C ABI compatibility.
    pub use_sharp_yuv: c_int,

    /// minimum permissible quality factor
    pub qmin: c_int,
    /// maximum permissible quality factor
    pub qmax: c_int,
}

/// Enumerate some predefined settings for WebPConfig, depending on the type
/// of source picture. These presets are used when calling WebPConfigPreset().
#[repr(C)]
pub enum WebPPreset {
    /// default preset.
    WebpPresetDefault,
    /// digital picture, like portrait, inner shot
    WebpPresetPicture,
    /// outdoor photograph, with natural lighting
    WebpPresetPhoto,
    /// hand or line drawing, with high-contrast details
    WebpPresetDrawing,
    /// small-sized colorful images
    WebpPresetIcon,
    /// text-like
    WebpPresetText,
}

/// Should always be called, to initialize a fresh WebPConfig structure before
/// modification. Returns false in case of version mismatch. WebPConfigInit()
/// must have succeeded before using the 'config' object.
/// Note that the default values are lossless=0 and quality=75.
#[must_use]
#[inline(always)]
pub fn webp_config_init(config: *mut WebPConfig) -> c_int {
    unsafe {
        WebPConfigInitInternal(
            config,
            WebPPreset::WebpPresetDefault,
            /* quality= */ 75.0f32,
            WEBP_ENCODER_ABI_VERSION,
        )
    }
}

/// This function will initialize the configuration according to a predefined
/// set of parameters (referred to by 'preset') and a given quality factor.
/// This function can be called as a replacement to WebPConfigInit(). Will
/// return false in case of error.
#[must_use]
#[inline(always)]
pub fn webp_config_preset(config: *mut WebPConfig, preset: WebPPreset, quality: c_float) -> c_int {
    unsafe { WebPConfigInitInternal(config, preset, quality, WEBP_ENCODER_ABI_VERSION) }
}

//------------------------------------------------------------------------------
// Input / Output

/// Structure for storing auxiliary statistics.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WebPAuxStats {
    /// final size
    pub coded_size: c_int,

    /// peak-signal-to-noise ratio for Y/U/V/All/Alpha
    pub psnr: [c_float; 5],
    /// number of intra4/intra16/skipped macroblocks
    pub block_count: [c_int; 3],
    /// approximate number of bytes spent for header
    /// and mode-partition #0
    pub header_bytes: [c_int; 2],
    /// approximate number of bytes spent for
    /// DC/AC/uv coefficients for each (0..3) segments.
    pub residual_bytes: [[c_int; 4]; 3],
    /// number of macroblocks in each segments
    pub segment_size: [c_int; 4],
    /// quantizer values for each segments
    pub segment_quant: [c_int; 4],
    /// filtering strength for each segments [0..63]
    pub segment_level: [c_int; 4],
    /// size of the transparency data
    pub alpha_data_size: c_int,
    /// size of the enhancement layer data
    pub layer_data_size: c_int,
    /// lossless encoder statistics
    /// bit0:predictor bit1:cross-color transform
    /// bit2:subtract-green bit3:color indexing
    pub lossless_features: u32,
    /// number of precision bits of histogram
    pub histogram_bits: c_int,
    /// precision bits for predictor transform
    pub transform_bits: c_int,
    /// number of bits for color cache lookup
    pub cache_bits: c_int,
    /// number of color in palette, if used
    pub palette_size: c_int,
    /// final lossless size
    pub lossless_size: c_int,
    /// lossless header (transform, huffman etc) size
    pub lossless_hdr_size: c_int,
    /// lossless image data size
    pub lossless_data_size: c_int,
    /// precision bits for cross-color transform
    pub cross_color_transform_bits: c_int,

    /// padding for later use
    pub pad: [u32; 1],
}

/// Signature for output function. Should return true if writing was successful.
/// data/data_size is the segment of data to write, and 'picture' is for
/// reference (and so one can make use of picture->custom_ptr).
pub type WebPWriterFunction =
    unsafe extern "C" fn(data: *const u8, data_size: size_t, picture: *const WebPPicture) -> c_int;

/// WebPMemoryWrite: a special WebPWriterFunction that writes to memory using
/// the following WebPMemoryWriter object (to be set as a custom_ptr).
#[repr(C)]
#[derive(Default)]
pub struct WebPMemoryWriter {
    /// final buffer (of size 'max_size', larger than 'size').
    pub mem: *mut u8,
    /// final size
    pub size: size_t,
    /// total capacity
    pub max_size: size_t,
    /// padding for later use
    pub pad: [u32; 1],
}

/// Progress hook, called from time to time to report progress. It can return
/// false to request an abort of the encoding process, or true otherwise if
/// everything is OK.
///
/// # Safety
///
/// The encoder guarantees that `picture` passed to a `WebPProgressHook` is
/// non-null, aligned, and valid for reads of a live `WebPPicture` carrying the
/// caller-configured `user_data` (in `anim_encode`, `picture` may be a view of
/// the encoder's internal canvas copy with the same `user_data`). Any stronger
/// preconditions required by the hook (such as dereferencing
/// `(*picture).user_data` as a pointer or mutating state through it) must be
/// upheld by the code that installs `WebPPicture::progress_hook` and calls an
/// encoding entry point (`WebPEncode`, `WebPAnimEncoderAdd`, etc.).
pub type WebPProgressHook =
    unsafe extern "C" fn(percent: c_int, picture: *const WebPPicture) -> c_int;

/// Color spaces.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum WebPEncCSP {
    /// chroma sampling
    /// 4:2:0
    #[default]
    WebpYuv420 = 0,
    /// WEBP_YUV420A: alpha channel variant
    /// WEBP_CSP_ALPHA_BIT:  bit that is set if alpha is present
    WebpYuv420aOrWebpCspAlphaBit = 4,
    /// bit-mask to get the UV sampling factors
    WebpCspUvMask = 3,
}

impl WebPEncCSP {
    pub const WEBP_YUV420A: WebPEncCSP = WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit;
    pub const WEBP_CSP_ALPHA_BIT: WebPEncCSP = WebPEncCSP::WebpYuv420aOrWebpCspAlphaBit;
}

/// Encoding error conditions.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
#[must_use]
pub enum WebPEncodingError {
    #[default]
    Vp8EncOk,
    /// memory error allocating objects
    Vp8EncErrorOutOfMemory,
    /// memory error while flushing bits
    Vp8EncErrorBitstreamOutOfMemory,
    /// a pointer parameter is NULL
    Vp8EncErrorNullParameter,
    /// configuration is invalid
    Vp8EncErrorInvalidConfiguration,
    /// picture has invalid width/height
    Vp8EncErrorBadDimension,
    /// partition is bigger than 512k
    Vp8EncErrorPartition0Overflow,
    /// partition is bigger than 16M
    Vp8EncErrorPartitionOverflow,
    /// error while flushing bytes
    Vp8EncErrorBadWrite,
    /// file is bigger than 4G
    Vp8EncErrorFileTooBig,
    /// abort request by user
    Vp8EncErrorUserAbort,
    /// list terminator. always last.
    Vp8EncErrorLast,
}

/// maximum width/height allowed (inclusive), in pixels
pub const WEBP_MAX_DIMENSION: u16 = 16383;

/// Main exchange structure (input samples, output bytes, statistics)
///
/// Once webp_picture_init() has been called, it's ok to make all the INPUT fields
/// (use_argb, y/u/v, argb, ...) point to user-owned data, even if
/// WebPPictureAlloc() has been called. Depending on the value use_argb,
/// it's guaranteed that either *argb or *y/*u/*v content will be kept untouched.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WebPPicture {
    //   INPUT
    //////////////
    /// Main flag for encoder selecting between ARGB or YUV input.
    /// It is recommended to use ARGB input (*argb, argb_stride) for lossless
    /// compression, and YUV input (*y, *u, *v, etc.) for lossy compression
    /// since these are the respective native colorspace for these formats.
    /// Note: Must remain `c_int` to match `int use_argb` in `encode.h`.
    pub use_argb: c_int,

    /// YUV input (mostly used for input to lossy compression)
    /// colorspace: should be YUV420 for now (=Y'CbCr).
    pub colorspace: WebPEncCSP,
    /// dimensions (less or equal to WEBP_MAX_DIMENSION)
    pub width: c_int,
    pub height: c_int,
    /// pointers to luma/chroma planes.
    pub y: *mut u8,
    pub u: *mut u8,
    pub v: *mut u8,
    /// luma/chroma strides.
    pub y_stride: c_int,
    pub uv_stride: c_int,
    /// pointer to the alpha plane
    pub a: *mut u8,
    /// stride of the alpha plane
    pub a_stride: c_int,
    /// padding for later use
    pub pad1: [u32; 2],

    /// ARGB input (mostly used for input to lossless compression)
    /// Pointer to argb (32 bit) plane.
    pub argb: *mut u32,
    /// This is stride in pixels units, not bytes.
    pub argb_stride: c_int,
    /// padding for later use
    pub pad2: [u32; 3],

    //   OUTPUT
    ///////////////
    /// Byte-emission hook, to store compressed bytes as they are ready.
    /// can be NULL
    pub writer: Option<WebPWriterFunction>,
    /// can be used by the writer.
    pub custom_ptr: *mut c_void,
    /// map for extra information (only for lossy compression mode)
    /// 1: intra type, 2: segment, 3: quant
    /// 4: intra-16 prediction mode,
    /// 5: chroma prediction mode,
    /// 6: bit cost, 7: distortion
    pub extra_info_type: c_int,

    /// if not NULL, points to an array of size
    /// ((width + 15) / 16) * ((height + 15) / 16) that
    /// will be filled with a macroblock map, depending
    /// on extra_info_type.
    pub extra_info: *mut u8,

    //   STATS AND REPORTS
    ///////////////////////////
    /// Pointer to side statistics (updated only if not NULL)
    pub stats: *mut WebPAuxStats,

    /// Error code for the latest error encountered during encoding
    pub error_code: WebPEncodingError,

    /// If not NULL, report progress during encoding.
    pub progress_hook: Option<WebPProgressHook>,

    /// this field is free to be set to any value and
    /// used during callbacks (like progress-report e.g.).
    pub user_data: *mut c_void,

    /// padding for later use
    pub pad3: [u32; 3],

    /// Unused for now
    pub pad4: *mut u8,
    pub pad5: *mut u8,
    /// padding for later use
    pub pad6: [u32; 8],

    // PRIVATE FIELDS
    ////////////////////
    /// row chunk of memory for yuva planes
    pub memory_: *mut c_void,
    /// and for argb too.
    pub memory_argb_: *mut c_void,
    /// padding for later use
    pub pad7: [*mut c_void; 2],
}

/// Should always be called, to initialize the structure. Returns false in case
/// of version mismatch. webp_picture_init() must have succeeded before using the
/// 'picture' object.
/// Note that, by default, use_argb is false and colorspace is WEBP_YUV420.
#[must_use]
#[inline(always)]
pub fn webp_picture_init(picture: *mut WebPPicture) -> c_int {
    unsafe {
        return WebPPictureInitInternal(picture, WEBP_ENCODER_ABI_VERSION);
    }
}

// Compile-time static assertions for C ABI layout compatibility.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<WebPConfig>() == 116);
    assert!(std::mem::align_of::<WebPConfig>() == 4);
    assert!(core::mem::offset_of!(WebPConfig, lossless) == 0);
    assert!(core::mem::offset_of!(WebPConfig, quality) == 4);
    assert!(core::mem::offset_of!(WebPConfig, method) == 8);
    assert!(core::mem::offset_of!(WebPConfig, image_hint) == 12);
    assert!(core::mem::offset_of!(WebPConfig, target_size) == 16);
    assert!(core::mem::offset_of!(WebPConfig, target_psnr) == 20);
    assert!(core::mem::offset_of!(WebPConfig, segments) == 24);
    assert!(core::mem::offset_of!(WebPConfig, sns_strength) == 28);
    assert!(core::mem::offset_of!(WebPConfig, filter_strength) == 32);
    assert!(core::mem::offset_of!(WebPConfig, filter_sharpness) == 36);
    assert!(core::mem::offset_of!(WebPConfig, filter_type) == 40);
    assert!(core::mem::offset_of!(WebPConfig, autofilter) == 44);
    assert!(core::mem::offset_of!(WebPConfig, alpha_compression) == 48);
    assert!(core::mem::offset_of!(WebPConfig, alpha_filtering) == 52);
    assert!(core::mem::offset_of!(WebPConfig, alpha_quality) == 56);
    assert!(core::mem::offset_of!(WebPConfig, pass) == 60);
    assert!(core::mem::offset_of!(WebPConfig, show_compressed) == 64);
    assert!(core::mem::offset_of!(WebPConfig, preprocessing) == 68);
    assert!(core::mem::offset_of!(WebPConfig, partitions) == 72);
    assert!(core::mem::offset_of!(WebPConfig, partition_limit) == 76);
    assert!(core::mem::offset_of!(WebPConfig, emulate_jpeg_size) == 80);
    assert!(core::mem::offset_of!(WebPConfig, thread_level) == 84);
    assert!(core::mem::offset_of!(WebPConfig, low_memory) == 88);
    assert!(core::mem::offset_of!(WebPConfig, near_lossless) == 92);
    assert!(core::mem::offset_of!(WebPConfig, exact) == 96);
    assert!(core::mem::offset_of!(WebPConfig, use_delta_palette) == 100);
    assert!(core::mem::offset_of!(WebPConfig, use_sharp_yuv) == 104);
    assert!(core::mem::offset_of!(WebPConfig, qmin) == 108);
    assert!(core::mem::offset_of!(WebPConfig, qmax) == 112);

    assert!(std::mem::size_of::<WebPAuxStats>() == 188);
    assert!(std::mem::align_of::<WebPAuxStats>() == 4);
    assert!(core::mem::offset_of!(WebPAuxStats, coded_size) == 0);
    assert!(core::mem::offset_of!(WebPAuxStats, psnr) == 4);

    assert!(std::mem::size_of::<WebPMemoryWriter>() == 32);
    assert!(std::mem::align_of::<WebPMemoryWriter>() == 8);
    assert!(core::mem::offset_of!(WebPMemoryWriter, mem) == 0);
    assert!(core::mem::offset_of!(WebPMemoryWriter, size) == 8);
    assert!(core::mem::offset_of!(WebPMemoryWriter, max_size) == 16);
    assert!(core::mem::offset_of!(WebPMemoryWriter, pad) == 24);

    assert!(std::mem::size_of::<WebPPicture>() == 256);
    assert!(std::mem::align_of::<WebPPicture>() == 8);
    assert!(core::mem::offset_of!(WebPPicture, use_argb) == 0);
    assert!(core::mem::offset_of!(WebPPicture, colorspace) == 4);
    assert!(core::mem::offset_of!(WebPPicture, width) == 8);
    assert!(core::mem::offset_of!(WebPPicture, height) == 12);
    assert!(core::mem::offset_of!(WebPPicture, y) == 16);
    assert!(core::mem::offset_of!(WebPPicture, u) == 24);
    assert!(core::mem::offset_of!(WebPPicture, v) == 32);
    assert!(core::mem::offset_of!(WebPPicture, y_stride) == 40);
    assert!(core::mem::offset_of!(WebPPicture, uv_stride) == 44);
    assert!(core::mem::offset_of!(WebPPicture, a) == 48);
    assert!(core::mem::offset_of!(WebPPicture, a_stride) == 56);
    assert!(core::mem::offset_of!(WebPPicture, pad1) == 60);
    assert!(core::mem::offset_of!(WebPPicture, argb) == 72);
    assert!(core::mem::offset_of!(WebPPicture, argb_stride) == 80);
    assert!(core::mem::offset_of!(WebPPicture, pad2) == 84);
    assert!(core::mem::offset_of!(WebPPicture, writer) == 96);
    assert!(core::mem::offset_of!(WebPPicture, custom_ptr) == 104);
    assert!(core::mem::offset_of!(WebPPicture, extra_info_type) == 112);
    assert!(core::mem::offset_of!(WebPPicture, extra_info) == 120);
    assert!(core::mem::offset_of!(WebPPicture, stats) == 128);
    assert!(core::mem::offset_of!(WebPPicture, error_code) == 136);
    assert!(core::mem::offset_of!(WebPPicture, progress_hook) == 144);
    assert!(core::mem::offset_of!(WebPPicture, user_data) == 152);
    assert!(core::mem::offset_of!(WebPPicture, pad3) == 160);
    assert!(core::mem::offset_of!(WebPPicture, pad4) == 176);
    assert!(core::mem::offset_of!(WebPPicture, pad5) == 184);
    assert!(core::mem::offset_of!(WebPPicture, pad6) == 192);
    assert!(core::mem::offset_of!(WebPPicture, memory_) == 224);
    assert!(core::mem::offset_of!(WebPPicture, memory_argb_) == 232);
    assert!(core::mem::offset_of!(WebPPicture, pad7) == 240);
};

#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(std::mem::size_of::<WebPConfig>() == 116);
    assert!(std::mem::align_of::<WebPConfig>() == 4);
    assert!(core::mem::offset_of!(WebPConfig, lossless) == 0);
    assert!(core::mem::offset_of!(WebPConfig, quality) == 4);
    assert!(core::mem::offset_of!(WebPConfig, method) == 8);
    assert!(core::mem::offset_of!(WebPConfig, image_hint) == 12);
    assert!(core::mem::offset_of!(WebPConfig, target_size) == 16);
    assert!(core::mem::offset_of!(WebPConfig, target_psnr) == 20);
    assert!(core::mem::offset_of!(WebPConfig, segments) == 24);
    assert!(core::mem::offset_of!(WebPConfig, sns_strength) == 28);
    assert!(core::mem::offset_of!(WebPConfig, filter_strength) == 32);
    assert!(core::mem::offset_of!(WebPConfig, filter_sharpness) == 36);
    assert!(core::mem::offset_of!(WebPConfig, filter_type) == 40);
    assert!(core::mem::offset_of!(WebPConfig, autofilter) == 44);
    assert!(core::mem::offset_of!(WebPConfig, alpha_compression) == 48);
    assert!(core::mem::offset_of!(WebPConfig, alpha_filtering) == 52);
    assert!(core::mem::offset_of!(WebPConfig, alpha_quality) == 56);
    assert!(core::mem::offset_of!(WebPConfig, pass) == 60);
    assert!(core::mem::offset_of!(WebPConfig, show_compressed) == 64);
    assert!(core::mem::offset_of!(WebPConfig, preprocessing) == 68);
    assert!(core::mem::offset_of!(WebPConfig, partitions) == 72);
    assert!(core::mem::offset_of!(WebPConfig, partition_limit) == 76);
    assert!(core::mem::offset_of!(WebPConfig, emulate_jpeg_size) == 80);
    assert!(core::mem::offset_of!(WebPConfig, thread_level) == 84);
    assert!(core::mem::offset_of!(WebPConfig, low_memory) == 88);
    assert!(core::mem::offset_of!(WebPConfig, near_lossless) == 92);
    assert!(core::mem::offset_of!(WebPConfig, exact) == 96);
    assert!(core::mem::offset_of!(WebPConfig, use_delta_palette) == 100);
    assert!(core::mem::offset_of!(WebPConfig, use_sharp_yuv) == 104);
    assert!(core::mem::offset_of!(WebPConfig, qmin) == 108);
    assert!(core::mem::offset_of!(WebPConfig, qmax) == 112);

    assert!(std::mem::size_of::<WebPAuxStats>() == 188);
    assert!(std::mem::align_of::<WebPAuxStats>() == 4);
    assert!(core::mem::offset_of!(WebPAuxStats, coded_size) == 0);
    assert!(core::mem::offset_of!(WebPAuxStats, psnr) == 4);

    assert!(std::mem::size_of::<WebPMemoryWriter>() == 16);
    assert!(std::mem::align_of::<WebPMemoryWriter>() == 4);
    assert!(core::mem::offset_of!(WebPMemoryWriter, mem) == 0);
    assert!(core::mem::offset_of!(WebPMemoryWriter, size) == 4);
    assert!(core::mem::offset_of!(WebPMemoryWriter, max_size) == 8);
    assert!(core::mem::offset_of!(WebPMemoryWriter, pad) == 12);

    assert!(std::mem::size_of::<WebPPicture>() == 172);
    assert!(std::mem::align_of::<WebPPicture>() == 4);
    assert!(core::mem::offset_of!(WebPPicture, use_argb) == 0);
    assert!(core::mem::offset_of!(WebPPicture, colorspace) == 4);
    assert!(core::mem::offset_of!(WebPPicture, width) == 8);
    assert!(core::mem::offset_of!(WebPPicture, height) == 12);
    assert!(core::mem::offset_of!(WebPPicture, y) == 16);
    assert!(core::mem::offset_of!(WebPPicture, u) == 20);
    assert!(core::mem::offset_of!(WebPPicture, v) == 24);
    assert!(core::mem::offset_of!(WebPPicture, y_stride) == 28);
    assert!(core::mem::offset_of!(WebPPicture, uv_stride) == 32);
    assert!(core::mem::offset_of!(WebPPicture, a) == 36);
    assert!(core::mem::offset_of!(WebPPicture, a_stride) == 40);
    assert!(core::mem::offset_of!(WebPPicture, pad1) == 44);
    assert!(core::mem::offset_of!(WebPPicture, argb) == 52);
    assert!(core::mem::offset_of!(WebPPicture, argb_stride) == 56);
    assert!(core::mem::offset_of!(WebPPicture, pad2) == 60);
    assert!(core::mem::offset_of!(WebPPicture, writer) == 72);
    assert!(core::mem::offset_of!(WebPPicture, custom_ptr) == 76);
    assert!(core::mem::offset_of!(WebPPicture, extra_info_type) == 80);
    assert!(core::mem::offset_of!(WebPPicture, extra_info) == 84);
    assert!(core::mem::offset_of!(WebPPicture, stats) == 88);
    assert!(core::mem::offset_of!(WebPPicture, error_code) == 92);
    assert!(core::mem::offset_of!(WebPPicture, progress_hook) == 96);
    assert!(core::mem::offset_of!(WebPPicture, user_data) == 100);
    assert!(core::mem::offset_of!(WebPPicture, pad3) == 104);
    assert!(core::mem::offset_of!(WebPPicture, pad4) == 116);
    assert!(core::mem::offset_of!(WebPPicture, pad5) == 120);
    assert!(core::mem::offset_of!(WebPPicture, pad6) == 124);
    assert!(core::mem::offset_of!(WebPPicture, memory_) == 156);
    assert!(core::mem::offset_of!(WebPPicture, memory_argb_) == 160);
    assert!(core::mem::offset_of!(WebPPicture, pad7) == 164);
};
