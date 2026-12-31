// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//!   WebP encoder: internal header.

use crate::dec::{MAX_NUM_PARTITIONS, NUM_BANDS, NUM_CTX, NUM_MB_SEGMENTS, NUM_PROBAS, NUM_TYPES};
use crate::dsp::BPS;
#[cfg(not(feature = "webp_disable_token_buffer"))]
use crate::enc::token_enc::VP8Tokens;
use crate::enc::VP8Residual;
use crate::utils::{VP8BitWriter, WebPWorker, WEBP_ALIGN_CST};
use crate::webp::encode::{WebPConfig, WebPEncodingError, WebPPicture};
use libc::{c_double, c_float, c_int, size_t};
use std::mem::size_of;
use std::ptr;

//------------------------------------------------------------------------------
// Various defines and enums

/// version numbers
pub const ENC_MAJ_VERSION: usize = 1;
pub const ENC_MIN_VERSION: usize = 6;
pub const ENC_REV_VERSION: usize = 0;

/// Maximum loop filter level
pub const MAX_LF_LEVELS: usize = 64;
/// last (inclusive) level with variable cost
pub const MAX_VARIABLE_LEVEL: usize = 67;
/// max level (note: max codable is 2047 + 67)
pub const MAX_LEVEL: usize = 2047;

/// Rate-distortion optimization levels
#[repr(C)]
#[derive(Debug, Eq, Ord, PartialEq, PartialOrd, Clone, Copy, Default)]
pub enum VP8RDLevel {
    /// no rd-opt
    #[default]
    RdOptNone = 0,
    /// basic scoring (no trellis)
    RdOptBasic = 1,
    /// perform trellis-quant on the final decision only
    RdOptTrellis = 2,
    /// trellis-quant for every scoring (much slower)
    RdOptTrellisAll = 3,
}

/// YUV-cache parameters. Cache is 32-bytes wide (= one cacheline).
/// The original or reconstructed samples can be accessed using VP8Scan[].
/// The predicted blocks can be accessed using offsets to 'yuv_p' and
/// the arrays VP8*ModeOffsets[].
/// * YUV Samples area ('yuv_in'/'yuv_out'/'yuv_out2') (see VP8Scan[] for accessing the blocks,
///   along with Y_OFF_ENC/U_OFF_ENC/V_OFF_ENC): +----+----+
///  Y_OFF_ENC  |YYYY|UUVV|
///  U_OFF_ENC  |YYYY|UUVV|
///  V_OFF_ENC  |YYYY|....| <- 25% wasted U/V area
///             |YYYY|....|
///             +----+----+
/// * Prediction area ('yuv_p', size = PRED_SIZE_ENC) Intra16 predictions (16x16 block each, two per
///   row): |I16DC16|I16TM16| |I16VE16|I16HE16| Chroma U/V predictions (16x8 block each, two per
///   row): |C8DC8|C8TM8| |C8VE8|C8HE8| Intra 4x4 predictions (4x4 block each) |I4DC4 I4TM4 I4VE4
///   I4HE4|I4RD4 I4VR4 I4LD4 I4VL4| |I4HD4 I4HU4 I4TMP .....|.......................| <- ~31%
///   wasted
pub const YUV_SIZE_ENC: usize = BPS as usize * 16;
/// Size in bytes of the prediction buffer for Intra16, chroma, and Intra4x4 predictions.
pub const PRED_SIZE_ENC: usize = 32 * BPS as usize + 16 * BPS as usize + 8 * BPS as usize;
pub const Y_OFF_ENC: usize = 0;
pub const U_OFF_ENC: usize = 16;
pub const V_OFF_ENC: usize = 16 + 8;

/// Layout of prediction blocks
/// intra 16x16
pub const I16DC16: usize = 0 * 16 * BPS as usize;
pub const I16TM16: usize = I16DC16 + 16;
pub const I16VE16: usize = 1 * 16 * BPS as usize;
pub const I16HE16: usize = I16VE16 + 16;
/// chroma 8x8, two U/V blocks side by side (hence: 16x8 each)
pub const C8DC8: usize = 2 * 16 * BPS as usize;
pub const C8TM8: usize = C8DC8 + 1 * 16;
pub const C8VE8: usize = 2 * 16 * BPS as usize + 8 * BPS as usize;
pub const C8HE8: usize = C8VE8 + 1 * 16;
/// intra 4x4
pub const I4DC4: usize = 3 * 16 * BPS as usize + 0;
pub const I4TM4: usize = I4DC4 + 4;
pub const I4VE4: usize = I4DC4 + 8;
pub const I4HE4: usize = I4DC4 + 12;
pub const I4RD4: usize = I4DC4 + 16;
pub const I4VR4: usize = I4DC4 + 20;
pub const I4LD4: usize = I4DC4 + 24;
pub const I4VL4: usize = I4DC4 + 28;
pub const I4HD4: usize = 3 * 16 * BPS as usize + 4 * BPS as usize;
pub const I4HU4: usize = I4HD4 + 4;
pub const I4TMP: usize = I4HD4 + 8;

/// type used for scores, rate, distortion
pub type ScoreT = i64;
/// Note that MAX_COST is not the maximum allowed by sizeof(score_t),
/// in order to allow overflowing computations.
pub const MAX_COST: ScoreT = 0x7fffffffffffff;

pub const QFIX: usize = 17;
#[inline(always)]
pub fn bias<T: std::ops::Shl<Output = T> + From<usize>>(b: T) -> T {
    b << T::from(QFIX - 8)
}
/// Fun fact: this is the _only_ line where we're actually being lossy and
/// discarding bits.
#[inline(always)]
pub fn quantdiv(n: u32, iq: u32, b: u32) -> c_int {
    // Wrapping arithmetic is used to limit the performance impact:
    // go/cl828855852-regression
    unsafe { (n.unchecked_mul(iq).unchecked_add(b)).wrapping_shr(QFIX as u32) as c_int }
}

/// quality below which error-diffusion is enabled
pub const ERROR_DIFFUSION_QUALITY: usize = 98;

//------------------------------------------------------------------------------
// Headers

/// 16b + 16b
pub type ProbaT = u32;
pub type ProbaArray = [[u8; NUM_PROBAS as usize]; NUM_CTX as usize];
pub type StatsArray = [[ProbaT; NUM_PROBAS as usize]; NUM_CTX as usize];
pub type CostArray = [[u16; MAX_VARIABLE_LEVEL + 1]; NUM_CTX as usize];
/// for easy casting
pub type CostArrayPtr = *mut [*mut u16; NUM_CTX as usize];
pub type CostArrayMap = [[*mut u16; NUM_CTX as usize]; 16];
/// filter stats
pub type LFStats = [[c_double; MAX_LF_LEVELS]; NUM_MB_SEGMENTS as usize];

/// segment features
#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8EncSegmentHeader {
    /// Actual number of segments. 1 segment only = unused.
    pub num_segments: c_int,
    /// whether to update the segment map or not.
    /// must be 0 if there's only 1 segment.
    pub update_map: c_int,
    /// bit-cost for transmitting the segment map
    pub size: c_int,
}

/// Struct collecting all frame-persistent probabilities.
#[repr(C)]
#[derive(Debug)]
pub struct VP8EncProba {
    /// probabilities for segment tree
    pub segments: [u8; 3],
    /// final probability of being skipped.
    pub skip_proba: u8,
    /// 1056 bytes
    pub coeffs: [[ProbaArray; NUM_BANDS as usize]; NUM_TYPES as usize],
    /// 4224 bytes
    pub stats: [[StatsArray; NUM_BANDS as usize]; NUM_TYPES as usize],
    /// 13056 bytes
    pub level_cost: [[CostArray; NUM_BANDS as usize]; NUM_TYPES as usize],
    /// 1536 bytes
    pub remapped_costs: [CostArrayMap; NUM_TYPES as usize],
    /// if true, need to call vp8_calculate_level_costs()
    pub dirty: c_int,
    /// Note: we always use skip_proba for now.
    pub use_skip_proba: c_int,
    /// number of skipped blocks
    pub nb_skip: c_int,
}

impl Default for VP8EncProba {
    fn default() -> Self {
        Self {
            segments: [0; 3],
            skip_proba: 0,
            coeffs: Default::default(),
            stats: Default::default(),
            level_cost: [[[[0; MAX_VARIABLE_LEVEL + 1]; NUM_CTX as usize]; NUM_BANDS as usize];
                NUM_TYPES as usize],
            remapped_costs: Default::default(),
            dirty: 0,
            use_skip_proba: 0,
            nb_skip: 0,
        }
    }
}

/// Filter parameters. Not actually used in the code (we don't perform
/// the in-loop filtering), but filled from user's config
#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8EncFilterHeader {
    /// filtering type: 0=complex, 1=simple
    pub simple: c_int,
    /// base filter level [0..63]
    pub level: c_int,
    /// [0..7]
    pub sharpness: c_int,
    /// delta filter level for i4x4 relative to i16x16
    pub i4x4_lf_delta: c_int,
}

//------------------------------------------------------------------------------
// Informations about the macroblocks.

// From tests on the C side, the representation we want is on 4 bytes (32 bits) in Linux:
// ????????????????aaaaaaaa?SSsuutt
// where:
//  - ? are unused bits
//  - aaaaaaaa = alpha
//  - SS = segment
//  - s = skip
//  - uu = uv_mode
//  - tt = type
// However, on Windows this struct occupies 8 bytes
#[cfg(target_os = "windows")]
pub type VP8MBInfoSize = u64;
#[cfg(not(target_os = "windows"))]
pub type VP8MBInfoSize = u32;

#[repr(C)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VP8MBInfo(pub VP8MBInfoSize);

// This could be shortened with the `bitfield` crate, but manual accessors avoid
// an extra crate dependency.
impl VP8MBInfo {
    #[inline]
    pub fn type_(&self) -> VP8MBInfoSize {
        self.0 & 0b11
    }

    #[inline]
    pub fn set_type(&mut self, value: VP8MBInfoSize) {
        self.0 = (self.0 & !0b11) | (value & 0b11);
    }

    #[inline]
    pub fn uv_mode(&self) -> VP8MBInfoSize {
        (self.0 >> 2) & 0b11
    }

    #[inline]
    pub fn set_uv_mode(&mut self, value: VP8MBInfoSize) {
        self.0 = (self.0 & !(0b11 << 2)) | ((value & 0b11) << 2);
    }

    #[inline]
    pub fn skip(&self) -> VP8MBInfoSize {
        (self.0 >> 4) & 0b1
    }

    #[inline]
    pub fn set_skip(&mut self, value: VP8MBInfoSize) {
        self.0 = (self.0 & !(0b1 << 4)) | ((value & 0b1) << 4);
    }

    #[inline]
    pub fn segment(&self) -> VP8MBInfoSize {
        (self.0 >> 5) & 0b11
    }

    #[inline]
    pub fn set_segment(&mut self, value: VP8MBInfoSize) {
        self.0 = (self.0 & !(0b11 << 5)) | ((value & 0b11) << 5);
    }

    #[inline]
    pub fn alpha(&self) -> u8 {
        ((self.0 >> 8) & 0xff) as u8
    }

    #[inline]
    pub fn set_alpha(&mut self, value: u8) {
        self.0 = (self.0 & !(0xff << 8)) | ((value as VP8MBInfoSize) << 8);
    }
}
#[cfg(target_os = "windows")]
const _: () = assert!(size_of::<VP8MBInfo>() == 8);
#[cfg(not(target_os = "windows"))]
const _: () = assert!(size_of::<VP8MBInfo>() == 4);

#[repr(C)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VP8Matrix {
    /// quantizer steps
    pub q: [u16; 16],
    /// reciprocals, fixed point.
    pub iq: [u16; 16],
    /// rounding bias
    pub bias: [u32; 16],
    /// value below which a coefficient is zeroed
    pub zthresh: [u32; 16],
    /// frequency boosters for slight sharpening
    pub sharpen: [u16; 16],
}

#[repr(C)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VP8SegmentInfo {
    /// quantization matrices
    pub y1: VP8Matrix,
    pub y2: VP8Matrix,
    pub uv: VP8Matrix,
    /// quant-susceptibility, range [-127,127]. Zero is neutral.
    pub alpha: c_int,
    /// Lower values indicate a lower risk of blurriness.
    /// filter-susceptibility, range [0,255].
    pub beta: c_int,
    /// final segment quantizer.
    pub quant: c_int,
    /// final in-loop filtering strength
    pub fstrength: c_int,
    /// max edge delta (for filtering strength)
    pub max_edge: c_int,
    /// minimum distortion required to trigger filtering record
    pub min_disto: c_int,
    /// reactivities
    pub lambda_i16: c_int,
    pub lambda_i4: c_int,
    pub lambda_uv: c_int,
    pub lambda_mode: c_int,
    pub tlambda: c_int,
    pub lambda_trellis_i16: c_int,
    pub lambda_trellis_i4: c_int,
    pub lambda_trellis_uv: c_int,

    /// lambda values for distortion-based evaluation
    /// penalty for using Intra4
    pub i4_penalty: ScoreT,
}

/// DError[u/v][top or left]
pub type DError = [[i8; 2]; 2];

/// Handy transient struct to accumulate score and info during RD-optimization
/// and mode evaluation.
#[repr(C)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VP8ModeScore {
    /// Distortion
    pub d: ScoreT,
    /// Spectral distortion
    pub sd: ScoreT,
    /// Header bits
    pub h: ScoreT,
    /// Rate
    pub r: ScoreT,
    /// Score
    pub score: ScoreT,
    /// Quantized levels for luma-DC.
    pub y_dc_levels: [i16; 16],
    /// Quantized levels for luma-AC.
    pub y_ac_levels: [[i16; 16]; 16],
    /// Quantized levels for chroma.
    pub uv_levels: [[i16; 16]; 4 + 4],
    /// mode number for intra16 prediction
    pub mode_i16: c_int,
    /// mode numbers for intra4 predictions
    pub modes_i4: [u8; 16],
    /// mode number of chroma prediction
    pub mode_uv: c_int,
    /// non-zero blocks
    pub nz: u32,
    /// DC diffusion errors for U/V for blocks #1/2/3
    pub derr: [[i8; 3]; 2],
}

/// Iterator structure to iterate through macroblocks, pointing to the
/// right neighbouring data (samples, predictions, contexts, ...)
#[repr(C)]
#[derive(Debug)]
pub struct VP8EncIterator {
    /// current macroblock
    pub x: c_int,
    pub y: c_int,
    /// input samples
    pub yuv_in: *mut u8,
    /// output samples
    pub yuv_out: *mut u8,
    /// secondary buffer swapped with yuv_out.
    pub yuv_out2: *mut u8,
    /// scratch buffer for prediction
    pub yuv_p: *mut u8,
    /// back-pointer
    pub enc: *mut VP8Encoder,
    /// current macroblock
    pub mb: *mut VP8MBInfo,
    /// current bit-writer
    pub bw: *mut VP8BitWriter,
    /// intra mode predictors (4x4 blocks)
    pub preds: *mut u8,
    /// non-zero pattern
    pub nz: *mut u32,
    /// 32 + 5 OR 32 + 8 boundary samples needed by intra4x4
    pub i4_boundary: [u8; if cfg!(target_arch = "aarch64") && BPS == 32 { 40 } else { 37 }],
    /// top intra4x4 mode predictor
    pub i4_top: *mut u8,
    /// current intra4x4 mode being tested
    pub i4: c_int,
    /// top-non-zero context.
    pub top_nz: [c_int; 9],
    /// left-non-zero. left_nz[8] is independent.
    pub left_nz: [c_int; 9],
    /// bit counters for coded levels.
    pub bit_count: [[u64; 3]; 4],
    /// macroblock bit-cost for luma
    pub luma_bits: u64,
    /// macroblock bit-cost for chroma
    pub uv_bits: u64,
    /// filter stats (borrowed from enc)
    pub lf_stats: *mut LFStats,
    /// if true, perform extra level optimisation
    pub do_trellis: c_int,
    /// number of mb still to be processed
    pub count_down: c_int,
    /// starting counter value (for progress)
    pub count_down0: c_int,
    /// saved initial progress percent
    pub percent0: c_int,

    /// left error diffusion (u/v)
    pub left_derr: DError,
    /// top diffusion error - NULL if disabled
    pub top_derr: *mut DError,

    /// left luma samples (addressable from index -1 to 15).
    pub y_left: *mut u8,
    /// left u samples (addressable from index -1 to 7)
    pub u_left: *mut u8,
    /// left v samples (addressable from index -1 to 7)
    pub v_left: *mut u8,

    /// top luma samples at position 'x'
    pub y_top: *mut u8,
    /// top u/v samples at position 'x', packed as 16 bytes
    pub uv_top: *mut u8,

    /// memory for storing y/u/v_left
    pub yuv_left_mem: [u8; 17 + 16 + 16 + 8 + WEBP_ALIGN_CST],
    /// memory for yuv*
    pub yuv_mem: [u8; 3 * YUV_SIZE_ENC + PRED_SIZE_ENC + WEBP_ALIGN_CST],
}

// in iterator.c

//------------------------------------------------------------------------------
// Paginated token buffer

#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8TBuffer {
    /// first page
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    pub pages: *mut VP8Tokens,
    /// last page
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    pub last_page: *mut *mut VP8Tokens,
    /// set to (*last_page)->tokens
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    pub tokens: *mut u16,
    /// how many free tokens left before the page is full
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    pub left: c_int,
    /// number of tokens per page
    #[cfg(not(feature = "webp_disable_token_buffer"))]
    pub page_size: c_int,
    /// true in case of malloc error
    pub error: c_int,
}

//------------------------------------------------------------------------------
// VP8Encoder

#[repr(C)]
#[derive(Debug, Default)]
pub struct VP8Encoder {
    /// user configuration and parameters
    pub config: *const WebPConfig,
    /// input / output picture
    pub pic: *mut WebPPicture,

    /// headers
    /// filtering information
    pub filter_hdr: VP8EncFilterHeader,
    /// segment information
    pub segment_hdr: VP8EncSegmentHeader,

    /// VP8's profile, deduced from Config.
    pub profile: c_int,

    /// dimension, in macroblock units.
    pub mb_w: c_int,
    pub mb_h: c_int,
    /// stride of the *preds prediction plane (=4*mb_w + 1)
    pub preds_w: c_int,

    /// number of partitions (1, 2, 4 or 8 = MAX_NUM_PARTITIONS)
    pub num_parts: c_int,

    /// per-partition boolean decoders.
    /// part0
    pub bw: VP8BitWriter,
    /// token partitions
    pub parts: [VP8BitWriter; MAX_NUM_PARTITIONS as usize],
    /// token buffer
    pub tokens: VP8TBuffer,

    /// for progress
    pub percent: c_int,

    /// transparency blob
    pub has_alpha: c_int,
    /// non-NULL if transparency is present
    pub alpha_data: *mut u8,
    pub alpha_data_size: u32,
    pub alpha_worker: WebPWorker,

    /// quantization info (one set of DC/AC dequant factor per segment)
    pub dqm: [VP8SegmentInfo; NUM_MB_SEGMENTS as usize],
    /// nominal quantizer value. Only used for relative coding of segments' quant.
    pub base_quant: c_int,
    /// global susceptibility (<=> complexity)
    pub alpha: c_int,
    /// U/V quantization susceptibility
    pub uv_alpha: c_int,
    /// global offset of quantizers, shared by all segments
    pub dq_y1_dc: c_int,
    pub dq_y2_dc: c_int,
    pub dq_y2_ac: c_int,
    pub dq_uv_dc: c_int,
    pub dq_uv_ac: c_int,

    /// probabilities and statistics
    pub proba: VP8EncProba,
    /// sum of Y/U/V/A squared errors for all macroblocks
    pub sse: [u64; 4],
    /// pixel count for the sse[] stats
    pub sse_count: u64,
    pub coded_size: c_int,
    pub residual_bytes: [[c_int; 4]; 3],
    pub block_count: [c_int; 3],

    /// quality/speed settings
    /// 0=fastest, 6=best/slowest.
    pub method: c_int,
    /// Deduced from method.
    pub rd_opt_level: VP8RDLevel,
    /// partition #0 safeness factor
    pub max_i4_header_bits: c_int,
    /// rough limit for header bits per MB
    pub mb_header_limit: c_int,
    /// derived from config->thread_level
    pub thread_level: c_int,
    /// derived from config->target_XXX
    pub do_search: c_int,
    /// if true, use token buffer
    pub use_tokens: c_int,

    /// Memory
    /// contextual macroblock infos (mb_w + 1)
    pub mb_info: *mut VP8MBInfo,
    /// predictions modes: (4*mb_w+1) * (4*mb_h+1)
    pub preds: *mut u8,
    /// non-zero bit context: mb_w+1
    pub nz: *mut u32,
    /// top luma samples.
    pub y_top: *mut u8,
    /// top u/v samples. U and V are packed into 16 bytes (8 U + 8 V)
    pub uv_top: *mut u8,
    /// autofilter stats (if NULL, autofilter is off)
    pub lf_stats: *mut LFStats,
    /// diffusion error (NULL if disabled)
    pub top_derr: *mut DError,
}

//------------------------------------------------------------------------------
// internal functions. Not public.

//------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use crate::enc::vp8i_enc::VP8MBInfo;
    use googletest::prelude::*;

    #[gtest]
    fn test_vp8_mb_info() -> Result<()> {
        #[cfg(target_os = "windows")]
        verify_eq!(8, size_of::<VP8MBInfo>())?;
        #[cfg(not(target_os = "windows"))]
        verify_eq!(4, size_of::<VP8MBInfo>())?;

        // 0xa157 = 1010000101010111
        //          aaaaaaaa?SSsuutt
        // => alpha = 161, segment=2, skip=1, uv_mode=1, type=3
        let value = VP8MBInfo(0xa157);

        verify_eq!(161, value.alpha())?;
        verify_eq!(3, value.type_())?;
        verify_eq!(1, value.uv_mode())?;
        verify_eq!(1, value.skip())?;
        verify_eq!(2, value.segment())?;

        let mut built = VP8MBInfo::default();
        built.set_type(3);
        built.set_uv_mode(1);
        built.set_skip(1);
        built.set_segment(2);
        built.set_alpha(161);
        verify_eq!(built, value)?;

        // Overwriting a field masks extra high bits and leaves neighbor fields intact.
        built.set_type(0b1101);
        verify_eq!(built, VP8MBInfo(0xa155))?;
        built.set_uv_mode(0b1110);
        verify_eq!(built, VP8MBInfo(0xa159))?;
        built.set_skip(0b10);
        verify_eq!(built, VP8MBInfo(0xa149))?;
        built.set_segment(0b1101);
        verify_eq!(built, VP8MBInfo(0xa129))?;
        built.set_alpha(0x42);
        verify_eq!(built, VP8MBInfo(0x4229))?;
        verify_eq!(1, built.type_())?;
        verify_eq!(2, built.uv_mode())?;
        verify_eq!(0, built.skip())?;
        verify_eq!(1, built.segment())?;
        verify_eq!(0x42, built.alpha())?;

        Ok(())
    }
}
