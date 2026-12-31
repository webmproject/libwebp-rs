// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Quantizer initialization

use crate::dec::{VP8Decoder, VP8QuantMatrix, VP8SegmentHeader, NUM_MB_SEGMENTS};
use crate::utils::{vp8_get, vp8_get_signed_value, vp8_get_value, VP8BitReader};
use libc::c_int;

#[inline(always)]
fn clip(v: c_int, max: c_int) -> usize {
    (if v < 0 {
        0
    } else if v > max {
        max as usize
    } else {
        v as usize
    })
}

/// DC dequantization lookup table (VP8 spec / RFC 6386, section 14.1).
#[rustfmt::skip]
const DC_TABLE: [u8; 128] = [
  4,     5,   6,   7,   8,   9,  10,  10,
  11,   12,  13,  14,  15,  16,  17,  17,
  18,   19,  20,  20,  21,  21,  22,  22,
  23,   23,  24,  25,  25,  26,  27,  28,
  29,   30,  31,  32,  33,  34,  35,  36,
  37,   37,  38,  39,  40,  41,  42,  43,
  44,   45,  46,  46,  47,  48,  49,  50,
  51,   52,  53,  54,  55,  56,  57,  58,
  59,   60,  61,  62,  63,  64,  65,  66,
  67,   68,  69,  70,  71,  72,  73,  74,
  75,   76,  76,  77,  78,  79,  80,  81,
  82,   83,  84,  85,  86,  87,  88,  89,
  91,   93,  95,  96,  98, 100, 101, 102,
  104, 106, 108, 110, 112, 114, 116, 118,
  122, 124, 126, 128, 130, 132, 134, 136,
  138, 140, 143, 145, 148, 151, 154, 157
];

/// AC dequantization lookup table (VP8 spec / RFC 6386, section 14.1).
#[rustfmt::skip]
const AC_TABLE: [u16; 128] = [
  4,     5,   6,   7,   8,   9,  10,  11,
  12,   13,  14,  15,  16,  17,  18,  19,
  20,   21,  22,  23,  24,  25,  26,  27,
  28,   29,  30,  31,  32,  33,  34,  35,
  36,   37,  38,  39,  40,  41,  42,  43,
  44,   45,  46,  47,  48,  49,  50,  51,
  52,   53,  54,  55,  56,  57,  58,  60,
  62,   64,  66,  68,  70,  72,  74,  76,
  78,   80,  82,  84,  86,  88,  90,  92,
  94,   96,  98, 100, 102, 104, 106, 108,
  110, 112, 114, 116, 119, 122, 125, 128,
  131, 134, 137, 140, 143, 146, 149, 152,
  155, 158, 161, 164, 167, 170, 173, 177,
  181, 185, 189, 193, 197, 201, 205, 209,
  213, 217, 221, 225, 229, 234, 239, 245,
  249, 254, 259, 264, 269, 274, 279, 284
];

//------------------------------------------------------------------------------
// Paragraph 9.6

/// Parses VP8 quantization parameters from `br` and populates `dqm`.
///
/// # Safety
///
/// `br` must hold valid internal bit-reader state (as initialized by `vp8_init_bit_reader`)
/// whose buffer pointers (`buf`, `buf_end`, `buf_max`) refer to a live, readable, unmutated byte
/// buffer, disjoint from `br`, `hdr`, and `dqm`, for the duration of the call.
pub unsafe fn vp8_parse_quant(
    br: &mut VP8BitReader,
    hdr: &VP8SegmentHeader,
    dqm: &mut [VP8QuantMatrix; NUM_MB_SEGMENTS as usize],
) {
    // Note: `vp8_get_value` and `vp8_get` are declared safe despite dereferencing `br`'s raw
    // buffer pointers; `# Safety` supplies that precondition.
    let base_q0 = vp8_get_value(br, 7, c"global-header".as_ptr());
    let dqy1_dc = if vp8_get(br, c"global-header".as_ptr()) != 0 {
        // SAFETY: `br` satisfies `# Safety`.
        unsafe { vp8_get_signed_value(br, 4, c"global-header".as_ptr()) }
    } else {
        0
    };
    let dqy2_dc = if vp8_get(br, c"global-header".as_ptr()) != 0 {
        // SAFETY: `br` satisfies `# Safety`.
        unsafe { vp8_get_signed_value(br, 4, c"global-header".as_ptr()) }
    } else {
        0
    };
    let dqy2_ac = if vp8_get(br, c"global-header".as_ptr()) != 0 {
        // SAFETY: `br` satisfies `# Safety`.
        unsafe { vp8_get_signed_value(br, 4, c"global-header".as_ptr()) }
    } else {
        0
    };
    let dquv_dc = if vp8_get(br, c"global-header".as_ptr()) != 0 {
        // SAFETY: `br` satisfies `# Safety`.
        unsafe { vp8_get_signed_value(br, 4, c"global-header".as_ptr()) }
    } else {
        0
    };
    let dquv_ac = if vp8_get(br, c"global-header".as_ptr()) != 0 {
        // SAFETY: `br` satisfies `# Safety`.
        unsafe { vp8_get_signed_value(br, 4, c"global-header".as_ptr()) }
    } else {
        0
    };

    for i in 0..(NUM_MB_SEGMENTS as usize) {
        let q = if hdr.use_segment {
            if hdr.absolute_delta {
                hdr.quantizer[i] as c_int
            } else {
                hdr.quantizer[i] as c_int + base_q0 as c_int
            }
        } else {
            if i > 0 {
                dqm[i] = dqm[0].clone();
                continue;
            } else {
                base_q0 as c_int
            }
        };

        let m = &mut dqm[i];
        m.y1_mat[0] = DC_TABLE[clip(q + dqy1_dc, 127)] as c_int;
        m.y1_mat[1] = AC_TABLE[clip(q + 0, 127)] as c_int;

        m.y2_mat[0] = DC_TABLE[clip(q + dqy2_dc, 127)] as c_int * 2;
        // For all x in [0..284], x*155/100 is bitwise equal to (x*101581) >> 16.
        // The smallest precision for that is '(x*6349) >> 12' but 16 is a good
        // word size.
        m.y2_mat[1] = (AC_TABLE[clip(q + dqy2_ac, 127)] as c_int * 101581) >> 16;
        if m.y2_mat[1] < 8 {
            m.y2_mat[1] = 8
        };

        // The "117" is not a typo. The dequant_init function in the spec's
        // Reference Decoder Source Code
        // (http://tools.ietf.org/html/rfc6386#section-9.6 Page 145)
        // says to clamp the LHS value at 132, which is equal to
        // DC_TABLE[117].
        m.uv_mat[0] = DC_TABLE[clip(q + dquv_dc, 117)] as c_int;
        m.uv_mat[1] = AC_TABLE[clip(q + dquv_ac, 127)] as c_int;

        m.uv_quant = q + dquv_ac; // for dithering strength evaluation
    }
}

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use crate::dec::{
        vp8_new, vp8_parse_quant, VP8Decoder, VP8QuantMatrix, VP8SegmentHeader, NUM_MB_SEGMENTS,
    };
    use crate::utils::VP8BitReader;
    use googletest::prelude::*;
    use std::iter;

    #[test]
    fn test_parse_not_use_segment() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // The content of buf is just a random set of bytes and doesn't represent an expected valid
        // input.
        let buf = [
            0xd3u8, 0xa5, 0xf2, 0xb1, 0xc4, 0xe7, 0x09, 0xa8, 0xd6, 0x3e, 0x1c, 0x5b, 0x97, 0xf4,
            0x0a, 0x82,
        ];
        // Number of bytes that can be read packed by BITS bits.
        const BITS: usize = 64;
        let packed = buf.len() - (buf.len() % (BITS >> 3));
        let mut decoder = unsafe { vp8_new() };
        // TODO: b/425837989 - Switch to vp8_init_bit_reader / vp8_bit_reader_set_buffer.
        unsafe {
            (*decoder).br = VP8BitReader {
                value: 0,
                range: 0,
                bits: 0,
                buf: buf.as_ptr(),
                buf_end: buf.as_ptr().add(buf.len()),
                buf_max: buf.as_ptr().add(packed),
                eof: 0,
            };
            (*decoder).segment_hdr = VP8SegmentHeader {
                use_segment: false,
                update_map: false,
                absolute_delta: false,
                quantizer: [0, 1, 2, 3],
                filter_strength: [0; NUM_MB_SEGMENTS as usize],
            };
            (*decoder).dqm = iter::repeat(VP8QuantMatrix {
                y1_mat: [0; 2],
                y2_mat: [0; 2],
                uv_mat: [0; 2],

                uv_quant: 0,
                dither: 0,
            })
            .take(NUM_MB_SEGMENTS as usize)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        }

        unsafe {
            vp8_parse_quant(&mut (*decoder).br, &(*decoder).segment_hdr, &mut (*decoder).dqm);
        }

        // Observed values are:
        // base_q0: 52, dqy1_dc: 13, dqy2_dc: 0, dqy2_ac: -7, dquv_dc: -2, dquv_ac: 0
        // dqm: [
        //   { y1_mat: [60, 56], y2_mat: [94, 75], uv_mat: [46, 56], uv_quant: 52, dither: 0 },
        //   { y1_mat: [60, 56], y2_mat: [94, 75], uv_mat: [46, 56], uv_quant: 52, dither: 0 },
        //   { y1_mat: [60, 56], y2_mat: [94, 75], uv_mat: [46, 56], uv_quant: 52, dither: 0 },
        //   { y1_mat: [60, 56], y2_mat: [94, 75], uv_mat: [46, 56], uv_quant: 52, dither: 0 }
        // ]
        let want = VP8QuantMatrix {
            y1_mat: [60, 56],
            y2_mat: [94, 75],
            uv_mat: [46, 56],
            uv_quant: 52,
            dither: 0,
        };
        unsafe {
            verify_eq!((*decoder).dqm[0], want)?;
            verify_eq!((*decoder).dqm[1], want)?;
            verify_eq!((*decoder).dqm[2], want)?;
            verify_eq!((*decoder).dqm[3], want)?;
        }

        Ok(())
    }

    #[test]
    fn test_parse_use_segment_no_absolute() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // The content of buf is just a random set of bytes and doesn't represent an expected valid
        // input.
        let buf = [
            0xd3u8, 0xa5, 0xf2, 0xb1, 0xc4, 0xe7, 0x09, 0xa8, 0xd6, 0x3e, 0x1c, 0x5b, 0x97, 0xf4,
            0x0a, 0x82,
        ];
        // Number of bytes that can be read packed by BITS bits.
        const BITS: usize = 64;
        let packed = buf.len() - (buf.len() % (BITS >> 3));
        let mut decoder = unsafe { vp8_new() };
        // TODO: b/425837989 - Switch to vp8_init_bit_reader / vp8_bit_reader_set_buffer.
        unsafe {
            (*decoder).br = VP8BitReader {
                value: 0,
                range: 0,
                bits: 0,
                buf: buf.as_ptr(),
                buf_end: buf.as_ptr().add(buf.len()),
                buf_max: buf.as_ptr().add(packed),
                eof: 0,
            };
            (*decoder).segment_hdr = VP8SegmentHeader {
                use_segment: true,
                update_map: false,
                absolute_delta: false,
                quantizer: [0, 1, 2, 3],
                filter_strength: [0; NUM_MB_SEGMENTS as usize],
            };
            (*decoder).dqm = std::iter::repeat(VP8QuantMatrix {
                y1_mat: [0; 2],
                y2_mat: [0; 2],
                uv_mat: [0; 2],

                uv_quant: 0,
                dither: 0,
            })
            .take(NUM_MB_SEGMENTS as usize)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        }

        unsafe {
            vp8_parse_quant(&mut (*decoder).br, &(*decoder).segment_hdr, &mut (*decoder).dqm);
        }

        // Observed values are:
        // base_q0: 52, dqy1_dc: 13, dqy2_dc: 0, dqy2_ac: -7, dquv_dc: -2, dquv_ac: 0
        // dqm: [
        //   { y1_mat: [60, 56], y2_mat: [94, 75], uv_mat: [46, 56], uv_quant: 52, dither: 0 },
        //   { y1_mat: [61, 57], y2_mat: [96, 77], uv_mat: [46, 57], uv_quant: 53, dither: 0 },
        //   { y1_mat: [62, 58], y2_mat: [98, 79], uv_mat: [47, 58], uv_quant: 54, dither: 0 },
        //   { y1_mat: [63, 60], y2_mat: [100, 80], uv_mat: [48, 60], uv_quant: 55, dither: 0 }
        // ]
        let want1 = VP8QuantMatrix {
            y1_mat: [60, 56],
            y2_mat: [94, 75],
            uv_mat: [46, 56],
            uv_quant: 52,
            dither: 0,
        };
        let want2 = VP8QuantMatrix {
            y1_mat: [61, 57],
            y2_mat: [96, 77],
            uv_mat: [46, 57],
            uv_quant: 53,
            dither: 0,
        };
        let want3 = VP8QuantMatrix {
            y1_mat: [62, 58],
            y2_mat: [98, 79],
            uv_mat: [47, 58],
            uv_quant: 54,
            dither: 0,
        };
        let want4 = VP8QuantMatrix {
            y1_mat: [63, 60],
            y2_mat: [100, 80],
            uv_mat: [48, 60],
            uv_quant: 55,
            dither: 0,
        };
        unsafe {
            verify_eq!((*decoder).dqm[0], want1)?;
            verify_eq!((*decoder).dqm[1], want2)?;
            verify_eq!((*decoder).dqm[2], want3)?;
            verify_eq!((*decoder).dqm[3], want4)?;
        }

        Ok(())
    }

    #[test]
    fn test_parse_use_segment_absolute() -> Result<()> {
        // This test validates the behavior as observed in the C version.
        // The content of buf is just a random set of bytes and doesn't represent an expected valid
        // input.
        let buf = [
            0xd3u8, 0xa5, 0xf2, 0xb1, 0xc4, 0xe7, 0x09, 0xa8, 0xd6, 0x3e, 0x1c, 0x5b, 0x97, 0xf4,
            0x0a, 0x82,
        ];
        // Number of bytes that can be read packed by BITS bits.
        const BITS: usize = 64;
        let packed = buf.len() - (buf.len() % (BITS >> 3));
        let mut decoder = unsafe { vp8_new() };
        // TODO: b/425837989 - Switch to vp8_init_bit_reader / vp8_bit_reader_set_buffer.
        unsafe {
            (*decoder).br = VP8BitReader {
                value: 0,
                range: 0,
                bits: 0,
                buf: buf.as_ptr(),
                buf_end: buf.as_ptr().add(buf.len()),
                buf_max: buf.as_ptr().add(packed),
                eof: 0,
            };
            (*decoder).segment_hdr = VP8SegmentHeader {
                use_segment: true,
                update_map: false,
                absolute_delta: true,
                quantizer: [0, 1, 2, 3],
                filter_strength: [0; NUM_MB_SEGMENTS as usize],
            };
            (*decoder).dqm = std::iter::repeat(VP8QuantMatrix {
                y1_mat: [0; 2],
                y2_mat: [0; 2],
                uv_mat: [0; 2],

                uv_quant: 0,
                dither: 0,
            })
            .take(NUM_MB_SEGMENTS as usize)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        }

        unsafe {
            vp8_parse_quant(&mut (*decoder).br, &(*decoder).segment_hdr, &mut (*decoder).dqm);
        }

        // Observed values are:
        // base_q0: 52, dqy1_dc: 13, dqy2_dc: 0, dqy2_ac: -7, dquv_dc: -2, dquv_ac: 0
        // dqm: [
        //   { y1_mat: [16, 4], y2_mat: [8, 8], uv_mat: [4, 4], uv_quant: 0, dither: 0 },
        //   { y1_mat: [17, 5], y2_mat: [10, 8], uv_mat: [4, 5], uv_quant: 1, dither: 0 },
        //   { y1_mat: [17, 6], y2_mat: [12, 8], uv_mat: [4, 6], uv_quant: 2, dither: 0 },
        //   { y1_mat: [18, 7], y2_mat: [14, 8], uv_mat: [5, 7], uv_quant: 3, dither: 0 }
        // ]
        let want1 = VP8QuantMatrix {
            y1_mat: [16, 4],
            y2_mat: [8, 8],
            uv_mat: [4, 4],
            uv_quant: 0,
            dither: 0,
        };
        let want2 = VP8QuantMatrix {
            y1_mat: [17, 5],
            y2_mat: [10, 8],
            uv_mat: [4, 5],
            uv_quant: 1,
            dither: 0,
        };
        let want3 = VP8QuantMatrix {
            y1_mat: [17, 6],
            y2_mat: [12, 8],
            uv_mat: [4, 6],
            uv_quant: 2,
            dither: 0,
        };
        let want4 = VP8QuantMatrix {
            y1_mat: [18, 7],
            y2_mat: [14, 8],
            uv_mat: [5, 7],
            uv_quant: 3,
            dither: 0,
        };
        unsafe {
            verify_eq!((*decoder).dqm[0], want1)?;
            verify_eq!((*decoder).dqm[1], want2)?;
            verify_eq!((*decoder).dqm[2], want3)?;
            verify_eq!((*decoder).dqm[3], want4)?;
        }

        Ok(())
    }
}
