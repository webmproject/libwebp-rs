// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Image transform methods for lossless encoder.

use crate::dsp::{
    div_round, get_vp8_cpu_info, vp8l_fast_s_log2, vp8l_predictor10_rust, vp8l_predictor11_rust,
    vp8l_predictor12_rust, vp8l_predictor13_rust, vp8l_predictor2_rust, vp8l_predictor3_rust,
    vp8l_predictor4_rust, vp8l_predictor5_rust, vp8l_predictor6_rust, vp8l_predictor7_rust,
    vp8l_predictor8_rust, vp8l_predictor9_rust, vp8l_sub_pixels, CPUFeature, VP8LAddVectorEqFunc,
    VP8LAddVectorFunc, VP8LBitEntropy, VP8LBundleColorMapFunc, VP8LCollectColorBlueTransformsFunc,
    VP8LCollectColorRedTransformsFunc, VP8LCombinedShannonEntropyFunc, VP8LCostFunc, VP8LDspInit,
    VP8LEncDspInitAVX2, VP8LEncDspInitNEON, VP8LEncDspInitSSE2, VP8LEncDspInitSSE41,
    VP8LGetCombinedEntropyUnrefinedFunc, VP8LGetEntropyUnrefinedFunc, VP8LMultipliers,
    VP8LPredictorAddSubFunc, VP8LPrefixCode, VP8LProcessEncBlueAndRedFunc, VP8LShannonEntropyFunc,
    VP8LStreaks, VP8LTransformColorFunc, VP8LVectorMismatchFunc, APPROX_LOG_MAX,
    APPROX_LOG_WITH_CORRECTION_MAX, LOG_2_PRECISION_BITS, LOG_2_RECIPROCAL_FIXED,
    LOG_2_RECIPROCAL_FIXED_DOUBLE, LOG_LOOKUP_IDX_MAX, PREFIX_LOOKUP_IDX_MAX,
    WEBP_NEON_OMIT_C_CODE, WEBP_USE_AVX2, WEBP_USE_NEON, WEBP_USE_SSE2, WEBP_USE_SSE41,
};
use crate::enc::VP8L_NON_TRIVIAL_SYM;
use crate::utils::BitsLog2Floor;
use crate::webp::format_constants::ARGB_BLACK;
use crate::webp_dsp_init_func;
use libc::{c_double, c_int};

/// lookup table for small values of log2(int) * (1 << LOG_2_PRECISION_BITS).
/// Obtained in Python with:
/// a = [ str(round((1<<23)*math.log2(i))) if i else "0" for i in range(256)]
/// print(',\n'.join(['  '+','.join(v)
///       for v in batched([i.rjust(9) for i in a],7)]))
pub static LOG2_TABLE: [u32; LOG_LOOKUP_IDX_MAX] = [
    0, 0, 8388608, 13295629, 16777216, 19477745, 21684237, 23549800, 25165824, 26591258, 27866353,
    29019816, 30072845, 31041538, 31938408, 32773374, 33554432, 34288123, 34979866, 35634199,
    36254961, 36845429, 37408424, 37946388, 38461453, 38955489, 39430146, 39886887, 40327016,
    40751698, 41161982, 41558811, 41943040, 42315445, 42676731, 43027545, 43368474, 43700062,
    44022807, 44337167, 44643569, 44942404, 45234037, 45518808, 45797032, 46069003, 46334996,
    46595268, 46850061, 47099600, 47344097, 47583753, 47818754, 48049279, 48275495, 48497560,
    48715624, 48929828, 49140306, 49347187, 49550590, 49750631, 49947419, 50141058, 50331648,
    50519283, 50704053, 50886044, 51065339, 51242017, 51416153, 51587818, 51757082, 51924012,
    52088670, 52251118, 52411415, 52569616, 52725775, 52879946, 53032177, 53182516, 53331012,
    53477707, 53622645, 53765868, 53907416, 54047327, 54185640, 54322389, 54457611, 54591338,
    54723604, 54854440, 54983876, 55111943, 55238669, 55364082, 55488208, 55611074, 55732705,
    55853126, 55972361, 56090432, 56207362, 56323174, 56437887, 56551524, 56664103, 56775645,
    56886168, 56995691, 57104232, 57211808, 57318436, 57424133, 57528914, 57632796, 57735795,
    57837923, 57939198, 58039632, 58139239, 58238033, 58336027, 58433234, 58529666, 58625336,
    58720256, 58814437, 58907891, 59000628, 59092661, 59183999, 59274652, 59364632, 59453947,
    59542609, 59630625, 59718006, 59804761, 59890898, 59976426, 60061354, 60145690, 60229443,
    60312620, 60395229, 60477278, 60558775, 60639726, 60720140, 60800023, 60879382, 60958224,
    61036555, 61114383, 61191714, 61268554, 61344908, 61420785, 61496188, 61571124, 61645600,
    61719620, 61793189, 61866315, 61939001, 62011253, 62083076, 62154476, 62225457, 62296024,
    62366182, 62435935, 62505289, 62574248, 62642816, 62710997, 62778797, 62846219, 62913267,
    62979946, 63046260, 63112212, 63177807, 63243048, 63307939, 63372484, 63436687, 63500551,
    63564080, 63627277, 63690146, 63752690, 63814912, 63876816, 63938405, 63999682, 64060650,
    64121313, 64181673, 64241734, 64301498, 64360969, 64420148, 64479040, 64537646, 64595970,
    64654014, 64711782, 64769274, 64826495, 64883447, 64940132, 64996553, 65052711, 65108611,
    65164253, 65219641, 65274776, 65329662, 65384299, 65438691, 65492840, 65546747, 65600416,
    65653847, 65707044, 65760008, 65812741, 65865245, 65917522, 65969575, 66021404, 66073013,
    66124403, 66175575, 66226531, 66277275, 66327806, 66378127, 66428240, 66478146, 66527847,
    66577345, 66626641, 66675737, 66724635, 66773336, 66821842, 66870154, 66918274, 66966204,
    67013944, 67061497,
];

/// lookup table for small values of int*log2(int) * (1 << LOG_2_PRECISION_BITS).
/// Obtained in Python with:
/// a=[ "%d"%i if i<(1<<32) else "%dull"%i
///     for i in [ round((1<<LOG_2_PRECISION_BITS)*math.log2(i)*i) if i
///     else 0 for i in range(256)]]
/// print(',\n '.join([','.join(v) for v in batched([i.rjust(15)
///                      for i in a],4)]))
// TODO: b/425837989 - consider renaming to const SLOG2_TABLE after removing C code
pub static kSLog2Table: [u64; LOG_LOOKUP_IDX_MAX] = [
    0,
    0,
    16777216,
    39886887,
    67108864,
    97388723,
    130105423,
    164848600,
    201326592,
    239321324,
    278663526,
    319217973,
    360874141,
    403539997,
    447137711,
    491600606,
    536870912,
    582898099,
    629637592,
    677049776,
    725099212,
    773754010,
    822985323,
    872766924,
    923074875,
    973887230,
    1025183802,
    1076945958,
    1129156447,
    1181799249,
    1234859451,
    1288323135,
    1342177280,
    1396409681,
    1451008871,
    1505964059,
    1561265072,
    1616902301,
    1672866655,
    1729149526,
    1785742744,
    1842638548,
    1899829557,
    1957308741,
    2015069397,
    2073105127,
    2131409817,
    2189977618,
    2248802933,
    2307880396,
    2367204859,
    2426771383,
    2486575220,
    2546611805,
    2606876748,
    2667365819,
    2728074942,
    2789000187,
    2850137762,
    2911484006,
    2973035382,
    3034788471,
    3096739966,
    3158886666,
    3221225472,
    3283753383,
    3346467489,
    3409364969,
    3472443085,
    3535699182,
    3599130679,
    3662735070,
    3726509920,
    3790452862,
    3854561593,
    3918833872,
    3983267519,
    4047860410,
    4112610476,
    4177515704,
    4242574127,
    4307783833,
    4373142952,
    4438649662,
    4504302186,
    4570098787,
    4636037770,
    4702117480,
    4768336298,
    4834692645,
    4901184974,
    4967811774,
    5034571569,
    5101462912,
    5168484389,
    5235634615,
    5302912235,
    5370315922,
    5437844376,
    5505496324,
    5573270518,
    5641165737,
    5709180782,
    5777314477,
    5845565671,
    5913933235,
    5982416059,
    6051013057,
    6119723161,
    6188545324,
    6257478518,
    6326521733,
    6395673979,
    6464934282,
    6534301685,
    6603775250,
    6673354052,
    6743037185,
    6812823756,
    6882712890,
    6952703725,
    7022795412,
    7092987118,
    7163278025,
    7233667324,
    7304154222,
    7374737939,
    7445417707,
    7516192768,
    7587062379,
    7658025806,
    7729082328,
    7800231234,
    7871471825,
    7942803410,
    8014225311,
    8085736859,
    8157337394,
    8229026267,
    8300802839,
    8372666477,
    8444616560,
    8516652476,
    8588773618,
    8660979393,
    8733269211,
    8805642493,
    8878098667,
    8950637170,
    9023257446,
    9095958945,
    9168741125,
    9241603454,
    9314545403,
    9387566451,
    9460666086,
    9533843800,
    9607099093,
    9680431471,
    9753840445,
    9827325535,
    9900886263,
    9974522161,
    10048232765,
    10122017615,
    10195876260,
    10269808253,
    10343813150,
    10417890516,
    10492039919,
    10566260934,
    10640553138,
    10714916116,
    10789349456,
    10863852751,
    10938425600,
    11013067604,
    11087778372,
    11162557513,
    11237404645,
    11312319387,
    11387301364,
    11462350205,
    11537465541,
    11612647010,
    11687894253,
    11763206912,
    11838584638,
    11914027082,
    11989533899,
    12065104750,
    12140739296,
    12216437206,
    12292198148,
    12368021795,
    12443907826,
    12519855920,
    12595865759,
    12671937032,
    12748069427,
    12824262637,
    12900516358,
    12976830290,
    13053204134,
    13129637595,
    13206130381,
    13282682202,
    13359292772,
    13435961806,
    13512689025,
    13589474149,
    13666316903,
    13743217014,
    13820174211,
    13897188225,
    13974258793,
    14051385649,
    14128568535,
    14205807192,
    14283101363,
    14360450796,
    14437855239,
    14515314443,
    14592828162,
    14670396151,
    14748018167,
    14825693972,
    14903423326,
    14981205995,
    15059041743,
    15136930339,
    15214871554,
    15292865160,
    15370910930,
    15449008641,
    15527158071,
    15605359001,
    15683611210,
    15761914485,
    15840268608,
    15918673369,
    15997128556,
    16075633960,
    16154189373,
    16232794589,
    16311449405,
    16390153617,
    16468907026,
    16547709431,
    16626560636,
    16705460444,
    16784408661,
    16863405094,
    16942449552,
    17021541845,
    17100681785,
];

/// These tables are derived using VP8LPrefixEncodeNoLUT.
pub const PREFIX_ENCODE_CODE: [VP8LPrefixCode; PREFIX_LOOKUP_IDX_MAX] = [
    VP8LPrefixCode { code: 0, extra_bits: 0 },
    VP8LPrefixCode { code: 0, extra_bits: 0 },
    VP8LPrefixCode { code: 1, extra_bits: 0 },
    VP8LPrefixCode { code: 2, extra_bits: 0 },
    VP8LPrefixCode { code: 3, extra_bits: 0 },
    VP8LPrefixCode { code: 4, extra_bits: 1 },
    VP8LPrefixCode { code: 4, extra_bits: 1 },
    VP8LPrefixCode { code: 5, extra_bits: 1 },
    VP8LPrefixCode { code: 5, extra_bits: 1 },
    VP8LPrefixCode { code: 6, extra_bits: 2 },
    VP8LPrefixCode { code: 6, extra_bits: 2 },
    VP8LPrefixCode { code: 6, extra_bits: 2 },
    VP8LPrefixCode { code: 6, extra_bits: 2 },
    VP8LPrefixCode { code: 7, extra_bits: 2 },
    VP8LPrefixCode { code: 7, extra_bits: 2 },
    VP8LPrefixCode { code: 7, extra_bits: 2 },
    VP8LPrefixCode { code: 7, extra_bits: 2 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 8, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 9, extra_bits: 3 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 10, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 11, extra_bits: 4 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 12, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 13, extra_bits: 5 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 14, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 15, extra_bits: 6 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 16, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
    VP8LPrefixCode { code: 17, extra_bits: 7 },
];

pub const PREFIX_ENCODE_EXTRA_BITS_VALUE: [u8; PREFIX_LOOKUP_IDX_MAX] = [
    0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6,
    7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62, 63, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 0, 1, 2, 3, 4,
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100,
    101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119,
    120, 121, 122, 123, 124, 125, 126, 127, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108,
    109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,
];

pub(super) fn fast_slog2_slow_rust(mut v: u32) -> u64 {
    debug_assert!(v as usize >= LOG_LOOKUP_IDX_MAX);
    if (v as usize) < APPROX_LOG_WITH_CORRECTION_MAX {
        let orig_v = v as u64;
        let (log_cnt, y) = if cfg!(not(feature = "webp_have_slow_clz_ctz")) {
            // use clz if available
            let log_cnt = BitsLog2Floor(v) as u64 - 7;
            let y = (1 << log_cnt) as u32;
            v >>= log_cnt;
            (log_cnt, y)
        } else {
            let mut log_cnt = 0u64;
            let mut y = 1u32;
            loop {
                log_cnt += 1;
                v = v >> 1;
                y = y << 1;
                if (v as usize) < LOG_LOOKUP_IDX_MAX {
                    break;
                }
            }
            (log_cnt, y)
        };
        // vf = (2^log_cnt) * Xf; where y = 2^log_cnt and Xf < 256
        // Xf = floor(Xf) * (1 + (v % y) / v)
        // log2(Xf) = log2(floor(Xf)) + log2(1 + (v % y) / v)
        // The correction factor: log(1 + d) ~ d; for very small d values, so
        // log2(1 + (v % y) / v) ~ LOG_2_RECIPROCAL * (v % y)/v
        let correction = (LOG_2_RECIPROCAL_FIXED * (orig_v & (y as u64 - 1))) as u64;
        orig_v * (LOG2_TABLE[v as usize] as u64 + (log_cnt << LOG_2_PRECISION_BITS)) + correction
    } else {
        (LOG_2_RECIPROCAL_FIXED_DOUBLE * (v as c_double) * (v as c_double).ln() + 0.5) as u64
    }
}

pub(super) fn fast_log2_slow_rust(mut v: u32) -> u32 {
    debug_assert!(v as usize >= LOG_LOOKUP_IDX_MAX);
    if (v as usize) < APPROX_LOG_WITH_CORRECTION_MAX {
        let orig_v = v;
        let (log_cnt, y) = if cfg!(not(feature = "webp_have_slow_clz_ctz")) {
            // use clz if available
            let log_cnt = BitsLog2Floor(v) as u32 - 7;
            let y = 1 << log_cnt;
            v >>= log_cnt;
            (log_cnt, y)
        } else {
            let mut log_cnt = 0u32;
            let mut y = 1u32;
            loop {
                log_cnt += 1;
                v = v >> 1;
                y = y << 1;
                if (v as usize) < LOG_LOOKUP_IDX_MAX {
                    break;
                }
            }
            (log_cnt, y)
        };
        let mut log_2 = LOG2_TABLE[v as usize] + (log_cnt << LOG_2_PRECISION_BITS) as u32;
        if orig_v as usize >= APPROX_LOG_MAX {
            // Since the division is still expensive, add this correction factor only
            // for large values of 'v'.
            let correction = (LOG_2_RECIPROCAL_FIXED * (orig_v & (y - 1)) as u64);
            log_2 += div_round(correction as i64, orig_v as i64) as u32;
        }
        log_2
    } else {
        (LOG_2_RECIPROCAL_FIXED_DOUBLE * (v as c_double).ln() + 0.5) as u32
    }
}

//------------------------------------------------------------------------------
// Methods to calculate Entropy (Shannon).

/// Compute the combined Shanon's entropy for distribution {X} and {X+Y}
fn combined_shannon_entropy_rust(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval = 0u64;
    let mut sum_x = 0u32;
    let mut sum_xy = 0u32;
    for i in 0..256 {
        let x_ = x[i];
        if x_ != 0 {
            let xy = x_ + y[i];
            sum_x = sum_x.wrapping_add(x_);
            retval = retval.wrapping_add(vp8l_fast_s_log2(x_));
            sum_xy = sum_xy.wrapping_add(xy);
            retval = retval.wrapping_add(vp8l_fast_s_log2(xy));
        } else if (y[i] != 0) {
            sum_xy += y[i];
            retval += vp8l_fast_s_log2(y[i]);
        }
    }
    retval = vp8l_fast_s_log2(sum_x).wrapping_add(vp8l_fast_s_log2(sum_xy)).wrapping_sub(retval);
    retval
}

fn shannon_entropy_rust(x: &[u32]) -> u64 {
    let mut retval = 0u64;
    let mut sum_x = 0u32;
    for &x_ in x {
        if x_ != 0 {
            sum_x = sum_x.wrapping_add(x_);
            retval = retval.wrapping_add(vp8l_fast_s_log2(x_));
        }
    }
    vp8l_fast_s_log2(sum_x).wrapping_sub(retval)
}

/// Initializes `entropy` with zeroed counters and `VP8L_NON_TRIVIAL_SYM`.
pub fn VP8LBitEntropyInit(entropy: &mut VP8LBitEntropy) {
    *entropy = VP8LBitEntropy { nonzero_code: VP8L_NON_TRIVIAL_SYM as u32, ..Default::default() };
}

/// Computes unrefined bit entropy and summary statistics for `array`.
pub fn VP8LBitsEntropyUnrefined(array: &[u32], entropy: &mut VP8LBitEntropy) {
    VP8LBitEntropyInit(entropy);

    for (i, &val) in array.iter().enumerate() {
        if val != 0 {
            entropy.sum = entropy.sum.wrapping_add(val);
            entropy.nonzero_code = i as u32;
            entropy.nonzeros += 1;
            entropy.entropy = entropy.entropy.wrapping_add(vp8l_fast_s_log2(val));
            entropy.max_val = entropy.max_val.max(val);
        }
    }
    entropy.entropy = vp8l_fast_s_log2(entropy.sum).wrapping_sub(entropy.entropy);
}

#[inline(always)]
fn get_entropy_unrefined_helper(
    val_prev: u32,
    i: usize,
    i_prev: usize,
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    let streak = (i - i_prev) as c_int;

    // Gather info for the bit entropy and Huffman cost.
    if val_prev != 0 {
        bit_entropy.sum = bit_entropy.sum.wrapping_add(val_prev.wrapping_mul(streak as u32));
        bit_entropy.nonzeros += streak;
        bit_entropy.nonzero_code = i_prev as u32;
        bit_entropy.entropy = bit_entropy
            .entropy
            .wrapping_add(vp8l_fast_s_log2(val_prev).wrapping_mul(streak as u64));
        bit_entropy.max_val = bit_entropy.max_val.max(val_prev);
        stats.counts[1] += (streak > 3) as c_int;
        stats.streaks[1][(streak > 3) as usize] += streak;
    } else {
        stats.counts[0] += (streak > 3) as c_int;
        stats.streaks[0][(streak > 3) as usize] += streak;
    }
}

fn get_entropy_unrefined_rust(
    x: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    *stats = VP8LStreaks::default();
    *bit_entropy =
        VP8LBitEntropy { nonzero_code: VP8L_NON_TRIVIAL_SYM as u32, ..Default::default() };

    let Some((&first, rest)) = x.split_first() else {
        return;
    };
    let mut i_prev = 0usize;
    let mut x_prev = first;

    for (offset, &x_) in rest.iter().enumerate() {
        let i = offset + 1;
        if x_ != x_prev {
            get_entropy_unrefined_helper(x_prev, i, i_prev, bit_entropy, stats);
            x_prev = x_;
            i_prev = i;
        }
    }
    get_entropy_unrefined_helper(x_prev, x.len(), i_prev, bit_entropy, stats);

    bit_entropy.entropy = vp8l_fast_s_log2(bit_entropy.sum).wrapping_sub(bit_entropy.entropy);
}

fn get_combined_entropy_unrefined_rust(
    x: &[u32],
    y: &[u32],
    bit_entropy: &mut VP8LBitEntropy,
    stats: &mut VP8LStreaks,
) {
    *stats = VP8LStreaks::default();
    *bit_entropy =
        VP8LBitEntropy { nonzero_code: VP8L_NON_TRIVIAL_SYM as u32, ..Default::default() };

    let len = x.len().min(y.len());
    debug_assert_eq!(x.len(), y.len());
    let mut pairs = x[..len].iter().zip(&y[..len]);
    let Some((&x0, &y0)) = pairs.next() else {
        return;
    };
    let mut i_prev = 0usize;
    let mut xy_prev = x0.wrapping_add(y0);

    for (offset, (&xi, &yi)) in pairs.enumerate() {
        let i = offset + 1;
        let xy = xi.wrapping_add(yi);
        if xy != xy_prev {
            get_entropy_unrefined_helper(xy_prev, i, i_prev, bit_entropy, stats);
            xy_prev = xy;
            i_prev = i;
        }
    }
    get_entropy_unrefined_helper(xy_prev, len, i_prev, bit_entropy, stats);

    bit_entropy.entropy = vp8l_fast_s_log2(bit_entropy.sum).wrapping_sub(bit_entropy.entropy);
}

//------------------------------------------------------------------------------

/// # Safety
///
/// If `num_pixels > 0`, the caller must ensure that, for the duration of the
/// call, `argb_data` is properly aligned, valid for reads and writes of
/// `num_pixels as usize` initialized `u32` elements within a single live
/// allocation, and not accessed through any other pointer or reference.
pub unsafe fn VP8LSubtractGreenFromBlueAndRed_C(argb_data: *mut u32, num_pixels: c_int) {
    for i in 0..num_pixels {
        // SAFETY: For `0 <= i < num_pixels`, the caller ensures `argb_data` is
        // properly aligned, valid for reads and writes of `num_pixels as usize`
        // initialized `u32` elements within a single live allocation, and not
        // accessed through any other pointer or reference for the duration of
        // the call.
        let argb = unsafe { *argb_data.add(i as usize) as c_int };
        let green = (argb >> 8) & 0xff;
        let new_r = ((((argb >> 16) & 0xff) - green) & 0xff) as u32;
        let new_b = ((((argb >> 0) & 0xff) - green) & 0xff) as u32;
        // SAFETY: Same preconditions as above guarantee `argb_data.add(i as usize)`
        // is properly aligned and valid for writes.
        unsafe {
            *argb_data.add(i as usize) = (argb as u32 & 0xff00ff00) | (new_r << 16) | new_b;
        }
    }
}

#[inline(always)]
fn color_transform_delta(color_pred: i8, color: i8) -> c_int {
    (color_pred as c_int * color as c_int) >> 5
}

#[inline(always)]
fn u32_to_s8(v: u32) -> i8 {
    (v & 0xff) as i8
}

/// # Safety
///
/// If `num_pixels > 0`, the caller must ensure that, for the duration of the
/// call:
/// - `m` is properly aligned, valid for reads of an initialized
///   `VP8LMultipliers` within a single live allocation, and not written
///   through any other pointer or reference.
/// - `data` is properly aligned, valid for reads and writes of
///   `num_pixels as usize` initialized `u32` elements within a single live
///   allocation, and not accessed through any other pointer or reference.
pub unsafe fn VP8LTransformColor_C(
    m: *const VP8LMultipliers, /* WEBP_RESTRICT */
    data: *mut u32,            /* WEBP_RESTRICT */
    num_pixels: c_int,
) {
    for i in 0..num_pixels {
        // SAFETY: For `0 <= i < num_pixels`, the caller ensures `data` is
        // properly aligned, valid for reads and writes of `num_pixels as usize`
        // initialized `u32` elements within a single live allocation, and not
        // accessed through any other pointer or reference for the duration of
        // the call.
        let argb = unsafe { *data.add(i as usize) };
        let green = u32_to_s8(argb >> 8);
        let red = u32_to_s8(argb >> 16);
        let mut new_red = red as c_int & 0xff;
        let mut new_blue = argb as c_int & 0xff;
        // SAFETY: Caller ensures `m` is properly aligned, valid for reads of an
        // initialized `VP8LMultipliers` within a single live allocation, and
        // not written through any other pointer or reference for the duration
        // of the call.
        new_red -= unsafe { color_transform_delta((*m).green_to_red as i8, green) };
        new_red &= 0xff;
        // SAFETY: Same precondition on `m` as above.
        new_blue -= unsafe { color_transform_delta((*m).green_to_blue as i8, green) };
        // SAFETY: Same precondition on `m` as above.
        new_blue -= unsafe { color_transform_delta((*m).red_to_blue as i8, red) };
        new_blue &= 0xff;
        // SAFETY: Same precondition on `data` as above guarantees
        // `data.add(i as usize)` is properly aligned and valid for writes.
        unsafe {
            *data.add(i as usize) =
                (argb & 0xff00ff00) | ((new_red as u32) << 16) | (new_blue as u32);
        }
    }
}

#[inline(always)]
fn transform_color_red(green_to_red: u8, argb: u32) -> u8 {
    let green = u32_to_s8(argb >> 8);
    let mut new_red = argb as c_int >> 16;
    new_red -= color_transform_delta(green_to_red as i8, green);
    (new_red & 0xff) as u8
}

#[inline(always)]
fn transform_color_blue(green_to_blue: u8, red_to_blue: u8, argb: u32) -> u8 {
    let green = u32_to_s8(argb >> 8);
    let red = u32_to_s8(argb >> 16);
    let mut new_blue = argb as c_int & 0xff;
    new_blue -= color_transform_delta(green_to_blue as i8, green);
    new_blue -= color_transform_delta(red_to_blue as i8, red);
    (new_blue & 0xff) as u8
}

pub fn VP8LCollectColorRedTransforms_C(
    mut argb: *const u32, /* WEBP_RESTRICT */
    stride: c_int,
    tile_width: c_int,
    mut tile_height: c_int,
    green_to_red: c_int,
    histo: *mut u32,
) {
    while tile_height > 0 {
        tile_height -= 1;
        for x in 0..tile_width {
            unsafe {
                *histo.add(transform_color_red(green_to_red as u8, *argb.add(x as usize)) as usize) += 1;
            }
        }
        argb = unsafe { argb.offset(stride as isize) };
    }
}

pub fn VP8LCollectColorBlueTransforms_C(
    mut argb: *const u32, /* WEBP_RESTRICT */
    stride: c_int,
    tile_width: c_int,
    mut tile_height: c_int,
    green_to_blue: c_int,
    red_to_blue: c_int,
    histo: *mut u32,
) {
    while tile_height > 0 {
        tile_height -= 1;
        for x in 0..tile_width {
            unsafe {
                *histo.add(transform_color_blue(
                    green_to_blue as u8,
                    red_to_blue as u8,
                    *argb.add(x as usize),
                ) as usize) += 1;
            }
        }
        argb = unsafe { argb.offset(stride as isize) };
    }
}

//------------------------------------------------------------------------------

/// # Safety
///
/// If `length > 0`, the caller must ensure that, for the duration of the call,
/// `array1` and `array2` are properly aligned, each valid for reads of
/// `length as usize` initialized `u32` elements within a single live allocation,
/// and neither range is written through any other pointer or reference.
unsafe fn vector_mismatch_rust(array1: *const u32, array2: *const u32, length: c_int) -> c_int {
    let mut match_len = 0;

    // SAFETY: For `0 <= match_len < length`, the caller ensures `array1` and
    // `array2` are properly aligned, each valid for reads of `length as usize`
    // initialized `u32` elements within a single live allocation, and neither
    // range is written through any other pointer or reference for the duration
    // of the call.
    while (match_len as c_int) < length
        && unsafe { *array1.add(match_len) == *array2.add(match_len) }
    {
        match_len += 1;
    }
    match_len as c_int
}

/// Bundles multiple (1, 2, 4 or 8) pixels into a single pixel.
pub fn VP8LBundleColorMap_C(
    row: *const u8, /* WEBP_RESTRICT */
    width: c_int,
    xbits: c_int,
    dst: *mut u32, /* WEBP_RESTRICT */
) {
    if xbits > 0 {
        let bit_depth = 1 << (3 - xbits);
        let mask = (1 << xbits) - 1;
        let mut code = 0xff000000u32;
        for x in 0..width {
            let xsub = x & mask;
            if xsub == 0 {
                code = 0xff000000;
            }
            code |= unsafe { *row.add(x as usize) as u32 } << (8 + bit_depth * xsub);
            unsafe {
                *dst.add((x >> xbits) as usize) = code;
            }
        }
    } else {
        for x in 0..width {
            unsafe {
                *dst.add(x as usize) = 0xff000000 | ((*row.add(x as usize) as u32) << 8);
            }
        }
    }
}

//------------------------------------------------------------------------------

pub(crate) fn extra_cost_rust(population: &[u32]) -> u32 {
    debug_assert!(population.len().is_multiple_of(2));
    let Some(&[p4, p5]) = population.get(4..6) else {
        return 0;
    };
    let mut cost = p4.wrapping_add(p5);
    for (i, pair) in population[6..].chunks_exact(2).enumerate() {
        cost = cost.wrapping_add((i as u32 + 2).wrapping_mul(pair[0].wrapping_add(pair[1])));
    }
    cost
}

//------------------------------------------------------------------------------

/// Adds `a[0..size]` and `b[0..size]` element-wise (wrapping on `u32` overflow) into
/// `out[0..size]`.
///
/// # Safety
///
/// If `size > 0`:
/// - `a` and `b` must be valid for reads of `size as usize` `u32` elements and properly aligned.
/// - `out` must be valid for writes of `size as usize` `u32` elements, properly aligned, and must
///   not overlap `a` or `b`.
unsafe fn add_vector_rust(
    a: *const u32, // WEBP_RESTRICT
    b: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    size: c_int,
) {
    for i in 0..size {
        // SAFETY: For `0 <= i < size`, the caller guarantees `a`, `b`, and `out` are valid,
        // aligned, and non-overlapping for at least `size as usize` `u32` elements.
        unsafe {
            *out.add(i as usize) = (*a.add(i as usize)).wrapping_add(*b.add(i as usize));
        }
    }
}

/// Adds `a[0..size]` into `out[0..size]` in place (wrapping on `u32` overflow).
///
/// # Safety
///
/// If `size > 0`:
/// - `a` must be valid for reads of `size as usize` `u32` elements and properly aligned.
/// - `out` must be valid for reads and writes of `size as usize` `u32` elements, properly aligned,
///   and must not overlap `a`.
unsafe fn add_vector_eq_rust(
    a: *const u32, // WEBP_RESTRICT
    out: *mut u32, // WEBP_RESTRICT
    size: c_int,
) {
    for i in 0..size {
        // SAFETY: For `0 <= i < size`, the caller guarantees `a` and `out` are valid, aligned, and
        // non-overlapping for at least `size as usize` `u32` elements.
        unsafe {
            *out.add(i as usize) = (*out.add(i as usize)).wrapping_add(*a.add(i as usize));
        }
    }
}

//------------------------------------------------------------------------------
// Image transforms.

/// # Safety
///
/// If `num_pixels > 0`, the caller must ensure that, for the duration of the
/// call:
/// - `in_` is properly aligned, valid for reads of `num_pixels as usize`
///   initialized `u32` elements within a single live allocation, and not
///   written through any other pointer or reference.
/// - `out` is properly aligned, valid for writes of `num_pixels as usize`
///   `u32` elements within a single live allocation, and not accessed through
///   any other pointer or reference.
unsafe fn predictor_sub0_rust(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    for i in 0..num_pixels {
        // SAFETY: For `0 <= i < num_pixels`, the caller ensures `in_` is
        // properly aligned and valid for reads of `num_pixels as usize`
        // initialized `u32` elements (not written through any other pointer or
        // reference) and `out` is properly aligned and valid for writes of
        // `num_pixels as usize` `u32` elements (not accessed through any other
        // pointer or reference) within their respective live allocations for
        // the duration of the call.
        unsafe {
            *out.add(i as usize) = vp8l_sub_pixels(*in_.add(i as usize), ARGB_BLACK);
        }
    }
}

/// # Safety
///
/// If `num_pixels > 0`, the caller must ensure that, for the duration of the
/// call:
/// - `in_` is properly aligned, `in_.offset(-1)` is valid for reads of
///   `num_pixels as usize + 1` initialized `u32` elements within a single live
///   allocation (with `in_` pointing into that same allocation), and the range
///   is not written through any other pointer or reference.
/// - `out` is properly aligned, valid for writes of `num_pixels as usize`
///   `u32` elements within a single live allocation, and not accessed through
///   any other pointer or reference.
unsafe fn predictor_sub1_rust(
    in_: *const u32,
    _upper: *const u32,
    num_pixels: c_int,
    out: *mut u32, // WEBP_RESTRICT
) {
    for i in 0..num_pixels {
        // SAFETY: For `0 <= i < num_pixels`, the caller ensures `in_` is
        // properly aligned and `in_.offset(-1)` is valid for reads of
        // `num_pixels as usize + 1` initialized `u32` elements within a single
        // live allocation containing `in_` (not written through any other
        // pointer or reference), and `out` is properly aligned and valid for
        // writes of `num_pixels as usize` `u32` elements within its live
        // allocation (not accessed through any other pointer or reference) for
        // the duration of the call.
        unsafe {
            *out.add(i as usize) =
                vp8l_sub_pixels(*in_.add(i as usize), *in_.offset(i as isize - 1));
        }
    }
}

/// It subtracts the prediction from the input pixel and stores the residual
/// in the output pixel.
macro_rules! generate_predictor_sub {
    ($predictor_sub_name:ident, $predictor_func:ident) => {
        fn $predictor_sub_name(
            in_: *const u32,
            upper: *const u32,
            num_pixels: c_int,
            out: *mut u32, //WEBP_RESTRICT
        ) {
            debug_assert!(!upper.is_null());
            for x in 0..num_pixels {
                unsafe {
                    let pred =
                        $predictor_func(in_.offset(x as isize - 1), upper.offset(x as isize));
                    *out.offset(x as isize) = vp8l_sub_pixels(*in_.offset(x as isize), pred);
                }
            }
        }
    };
}

generate_predictor_sub!(predictor_sub2_rust, vp8l_predictor2_rust);
generate_predictor_sub!(predictor_sub3_rust, vp8l_predictor3_rust);
generate_predictor_sub!(predictor_sub4_rust, vp8l_predictor4_rust);
generate_predictor_sub!(predictor_sub5_rust, vp8l_predictor5_rust);
generate_predictor_sub!(predictor_sub6_rust, vp8l_predictor6_rust);
generate_predictor_sub!(predictor_sub7_rust, vp8l_predictor7_rust);
generate_predictor_sub!(predictor_sub8_rust, vp8l_predictor8_rust);
generate_predictor_sub!(predictor_sub9_rust, vp8l_predictor9_rust);
generate_predictor_sub!(predictor_sub10_rust, vp8l_predictor10_rust);
generate_predictor_sub!(predictor_sub11_rust, vp8l_predictor11_rust);
generate_predictor_sub!(predictor_sub12_rust, vp8l_predictor12_rust);
generate_predictor_sub!(predictor_sub13_rust, vp8l_predictor13_rust);

//------------------------------------------------------------------------------

pub static mut VP8LSubtractGreenFromBlueAndRed: VP8LProcessEncBlueAndRedFunc = None;
pub static mut VP8LSubtractGreenFromBlueAndRed_SSE: VP8LProcessEncBlueAndRedFunc = None;

pub static mut VP8LTransformColor: VP8LTransformColorFunc = None;
pub static mut VP8LTransformColor_SSE: VP8LTransformColorFunc = None;

pub static mut VP8LCollectColorBlueTransforms: VP8LCollectColorBlueTransformsFunc = None;
pub static mut VP8LCollectColorBlueTransforms_SSE: VP8LCollectColorBlueTransformsFunc = None;
pub static mut VP8LCollectColorRedTransforms: VP8LCollectColorRedTransformsFunc = None;
pub static mut VP8LCollectColorRedTransforms_SSE: VP8LCollectColorRedTransformsFunc = None;

pub static mut VP8LExtraCost: VP8LCostFunc = None;
pub static mut VP8LCombinedShannonEntropy: VP8LCombinedShannonEntropyFunc = None;
pub static mut VP8LShannonEntropy: VP8LShannonEntropyFunc = None;

pub static mut VP8LGetEntropyUnrefined: VP8LGetEntropyUnrefinedFunc = None;
pub static mut VP8LGetCombinedEntropyUnrefined: VP8LGetCombinedEntropyUnrefinedFunc = None;

pub static mut VP8LAddVector: VP8LAddVectorFunc = None;
pub static mut VP8LAddVectorEq: VP8LAddVectorEqFunc = None;

/// Returns the first index where array1 and array2 are different.
pub static mut VP8LVectorMismatch: VP8LVectorMismatchFunc = None;
pub static mut VP8LBundleColorMap: VP8LBundleColorMapFunc = None;
pub static mut VP8LBundleColorMap_SSE: VP8LBundleColorMapFunc = None;

pub static mut VP8LPredictorsSub: [VP8LPredictorAddSubFunc; 16] = [None; 16];
pub static mut VP8LPredictorsSub_C: [VP8LPredictorAddSubFunc; 16] = [None; 16];
pub static mut VP8LPredictorsSub_SSE: [VP8LPredictorAddSubFunc; 16] = [None; 16];

/// Must be called before calling any of the above methods.
pub unsafe fn VP8LEncDspInit() {
    vp8l_enc_dsp_init();
}

webp_dsp_init_func!(vp8l_enc_dsp_init, {
    unsafe {
        VP8LDspInit();
    }

    unsafe {
        if !WEBP_NEON_OMIT_C_CODE {
            std::ptr::write(
                &raw mut VP8LSubtractGreenFromBlueAndRed,
                Some(VP8LSubtractGreenFromBlueAndRed_C),
            );

            std::ptr::write(&raw mut VP8LTransformColor, Some(VP8LTransformColor_C));
        }

        std::ptr::write(
            &raw mut VP8LCollectColorBlueTransforms,
            Some(VP8LCollectColorBlueTransforms_C),
        );
        std::ptr::write(
            &raw mut VP8LCollectColorRedTransforms,
            Some(VP8LCollectColorRedTransforms_C),
        );

        std::ptr::write(&raw mut VP8LExtraCost, Some(extra_cost_rust));
        std::ptr::write(&raw mut VP8LCombinedShannonEntropy, Some(combined_shannon_entropy_rust));
        std::ptr::write(&raw mut VP8LShannonEntropy, Some(shannon_entropy_rust));

        std::ptr::write(&raw mut VP8LGetEntropyUnrefined, Some(get_entropy_unrefined_rust));
        std::ptr::write(
            &raw mut VP8LGetCombinedEntropyUnrefined,
            Some(get_combined_entropy_unrefined_rust),
        );

        std::ptr::write(&raw mut VP8LAddVector, Some(add_vector_rust));
        std::ptr::write(&raw mut VP8LAddVectorEq, Some(add_vector_eq_rust));

        std::ptr::write(&raw mut VP8LVectorMismatch, Some(vector_mismatch_rust));
        std::ptr::write(&raw mut VP8LBundleColorMap, Some(VP8LBundleColorMap_C));
    }

    let vp8l_predictors_sub: &mut [VP8LPredictorAddSubFunc] =
        unsafe { &mut *&raw mut VP8LPredictorsSub };
    vp8l_predictors_sub[0] = Some(predictor_sub0_rust);
    vp8l_predictors_sub[1] = Some(predictor_sub1_rust);
    vp8l_predictors_sub[2] = Some(predictor_sub2_rust);
    vp8l_predictors_sub[3] = Some(predictor_sub3_rust);
    vp8l_predictors_sub[4] = Some(predictor_sub4_rust);
    vp8l_predictors_sub[5] = Some(predictor_sub5_rust);
    vp8l_predictors_sub[6] = Some(predictor_sub6_rust);
    vp8l_predictors_sub[7] = Some(predictor_sub7_rust);
    vp8l_predictors_sub[8] = Some(predictor_sub8_rust);
    vp8l_predictors_sub[9] = Some(predictor_sub9_rust);
    vp8l_predictors_sub[10] = Some(predictor_sub10_rust);
    vp8l_predictors_sub[11] = Some(predictor_sub11_rust);
    vp8l_predictors_sub[12] = Some(predictor_sub12_rust);
    vp8l_predictors_sub[13] = Some(predictor_sub13_rust);
    vp8l_predictors_sub[14] = Some(predictor_sub0_rust); // <- padding security sentinels
    vp8l_predictors_sub[15] = Some(predictor_sub0_rust);

    let vp8l_predictors_sub_c: &mut [VP8LPredictorAddSubFunc] =
        unsafe { &mut *&raw mut VP8LPredictorsSub_C };
    vp8l_predictors_sub_c[0] = Some(predictor_sub0_rust);
    vp8l_predictors_sub_c[1] = Some(predictor_sub1_rust);
    vp8l_predictors_sub_c[2] = Some(predictor_sub2_rust);
    vp8l_predictors_sub_c[3] = Some(predictor_sub3_rust);
    vp8l_predictors_sub_c[4] = Some(predictor_sub4_rust);
    vp8l_predictors_sub_c[5] = Some(predictor_sub5_rust);
    vp8l_predictors_sub_c[6] = Some(predictor_sub6_rust);
    vp8l_predictors_sub_c[7] = Some(predictor_sub7_rust);
    vp8l_predictors_sub_c[8] = Some(predictor_sub8_rust);
    vp8l_predictors_sub_c[9] = Some(predictor_sub9_rust);
    vp8l_predictors_sub_c[10] = Some(predictor_sub10_rust);
    vp8l_predictors_sub_c[11] = Some(predictor_sub11_rust);
    vp8l_predictors_sub_c[12] = Some(predictor_sub12_rust);
    vp8l_predictors_sub_c[13] = Some(predictor_sub13_rust);
    vp8l_predictors_sub_c[14] = Some(predictor_sub0_rust); // <- padding security sentinels
    vp8l_predictors_sub_c[15] = Some(predictor_sub0_rust);

    unsafe {
        // If defined, use CPUInfo() to overwrite some pointers with faster versions.
        let vp8_cpu_info = get_vp8_cpu_info();
        if let Some(get_cpu_info) = vp8_cpu_info {
            if WEBP_USE_SSE2 {
                if get_cpu_info(CPUFeature::Sse2) != 0 {
                    VP8LEncDspInitSSE2();
                    if WEBP_USE_SSE41 {
                        if get_cpu_info(CPUFeature::Sse4_1) != 0 {
                            VP8LEncDspInitSSE41();
                            if WEBP_USE_AVX2 {
                                if get_cpu_info(CPUFeature::Avx2) != 0 {
                                    VP8LEncDspInitAVX2();
                                }
                            }
                        }
                    }
                }
            }
        }

        if WEBP_USE_NEON {
            if WEBP_NEON_OMIT_C_CODE
                || vp8_cpu_info.map_or(false, |get_cpu_info| get_cpu_info(CPUFeature::Neon) != 0)
            {
                VP8LEncDspInitNEON();
            }
        }
    }

    unsafe {
        debug_assert!((&raw const VP8LSubtractGreenFromBlueAndRed).read().is_some());
        debug_assert!((&raw const VP8LTransformColor).read().is_some());
        debug_assert!((&raw const VP8LCollectColorBlueTransforms).read().is_some());
        debug_assert!((&raw const VP8LCollectColorRedTransforms).read().is_some());
        debug_assert!((&raw const VP8LExtraCost).read().is_some());
        debug_assert!((&raw const VP8LCombinedShannonEntropy).read().is_some());
        debug_assert!((&raw const VP8LShannonEntropy).read().is_some());
        debug_assert!((&raw const VP8LGetEntropyUnrefined).read().is_some());
        debug_assert!((&raw const VP8LGetCombinedEntropyUnrefined).read().is_some());
        debug_assert!((&raw const VP8LAddVector).read().is_some());
        debug_assert!((&raw const VP8LAddVectorEq).read().is_some());
        debug_assert!((&raw const VP8LVectorMismatch).read().is_some());
        debug_assert!((&raw const VP8LBundleColorMap).read().is_some());
    }

    for i in 0..16 {
        debug_assert!(vp8l_predictors_sub[i].is_some());
        debug_assert!(vp8l_predictors_sub_c[i].is_some());
    }
});

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_add_vector_wrapping_overflow() -> Result<()> {
        let a = [u32::MAX, u32::MAX, 10, 0];
        let b = [1, u32::MAX, u32::MAX - 5, u32::MAX];
        let mut out = [0u32; 4];

        // SAFETY: `a`, `b`, and `out` are distinct stack arrays of 4 `u32` elements.
        unsafe {
            add_vector_rust(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), out.len() as c_int);
        }
        expect_eq!(out, [0, u32::MAX - 1, 4, u32::MAX]);

        let mut out_eq = a;
        // SAFETY: `b` and `out_eq` are distinct stack arrays of 4 `u32` elements.
        unsafe {
            add_vector_eq_rust(b.as_ptr(), out_eq.as_mut_ptr(), out_eq.len() as c_int);
        }
        expect_eq!(out_eq, [0, u32::MAX - 1, 4, u32::MAX]);
        Ok(())
    }

    #[gtest]
    fn test_extra_cost_and_entropy_helpers() -> Result<()> {
        expect_eq!(extra_cost_rust(&[]), 0);
        expect_eq!(extra_cost_rust(&[1, 2, 3, 4]), 0);
        let pop = [0, 0, 0, 0, 10, 20, 3, 4, 1, 2];
        // Expected: (10 + 20) + 2 * (3 + 4) + 3 * (1 + 2) = 30 + 14 + 9 = 53.
        expect_eq!(extra_cost_rust(&pop), 53);
        // Wrapping overflow in p4 + p5, pair sum, weight product, and running sum.
        let pop_wrap = [0, 0, 0, 0, u32::MAX, 2, u32::MAX, 1];
        expect_eq!(extra_cost_rust(&pop_wrap), 1);

        expect_eq!(shannon_entropy_rust(&[]), 0);
        expect_eq!(shannon_entropy_rust(&[5]), 0);
        // Expected: kSLog2Table[10] - (kSLog2Table[3] + kSLog2Table[5] + kSLog2Table[2])
        // = 278_663_526 - (39_886_887 + 97_388_723 + 16_777_216) = 124_610_700.
        expect_eq!(shannon_entropy_rust(&[3, 5, 0, 2]), 124_610_700);

        let mut bit_entropy = VP8LBitEntropy::default();
        let mut stats = VP8LStreaks::default();
        get_entropy_unrefined_rust(&[], &mut bit_entropy, &mut stats);
        expect_eq!(bit_entropy.entropy, 0);
        expect_eq!(bit_entropy.nonzero_code, VP8L_NON_TRIVIAL_SYM as u32);
        expect_eq!(stats, VP8LStreaks::default());

        let dist_x = [0, 0, 0, 0, 2, 2, 2, 2, 0];
        let dist_y = [0, 0, 0, 0, 1, 1, 1, 1, 0];
        get_entropy_unrefined_rust(&dist_x, &mut bit_entropy, &mut stats);
        // Expected: kSLog2Table[8] - 4 * kSLog2Table[2] = 201_326_592 - 4 * 16_777_216.
        expect_eq!(bit_entropy.entropy, 134_217_728);
        expect_eq!(bit_entropy.sum, 8);
        expect_eq!(bit_entropy.nonzeros, 4);
        expect_eq!(bit_entropy.max_val, 2);
        expect_eq!(bit_entropy.nonzero_code, 4);
        expect_eq!(stats.counts, [1, 1]);
        expect_eq!(stats.streaks, [[1, 4], [0, 4]]);

        get_combined_entropy_unrefined_rust(&dist_x, &dist_y, &mut bit_entropy, &mut stats);
        // Expected: kSLog2Table[12] - 4 * kSLog2Table[3] = 360_874_141 - 4 * 39_886_887.
        expect_eq!(bit_entropy.entropy, 201_326_593);
        expect_eq!(bit_entropy.sum, 12);
        expect_eq!(bit_entropy.nonzeros, 4);
        expect_eq!(bit_entropy.max_val, 3);
        expect_eq!(bit_entropy.nonzero_code, 4);
        expect_eq!(stats.counts, [1, 1]);
        expect_eq!(stats.streaks, [[1, 4], [0, 4]]);

        // Wrapping addition xi + yi keeps all per-symbol sums < 256 (uses kSLog2Table only).
        get_combined_entropy_unrefined_rust(
            &[u32::MAX, 2, 3],
            &[1, 1, 0],
            &mut bit_entropy,
            &mut stats,
        );
        // Combined sums are [0, 3, 3]; entropy = kSLog2Table[6] - 2 * kSLog2Table[3].
        expect_eq!(bit_entropy.entropy, 50_331_649);
        expect_eq!(bit_entropy.sum, 6);
        expect_eq!(bit_entropy.nonzeros, 2);
        expect_eq!(bit_entropy.max_val, 3);
        expect_eq!(bit_entropy.nonzero_code, 1);
        expect_eq!(stats.counts, [0, 0]);
        expect_eq!(stats.streaks, [[1, 0], [2, 0]]);

        // Slow-path log2 >= 256 helper can be checked directly without touching global DSP tables.
        expect_eq!(fast_slog2_slow_rust(256), 256u64 * (8u64 << LOG_2_PRECISION_BITS));
        Ok(())
    }

    #[gtest]
    fn test_bit_entropy_init_and_unrefined() -> Result<()> {
        let expected_empty =
            VP8LBitEntropy { nonzero_code: VP8L_NON_TRIVIAL_SYM as u32, ..Default::default() };
        let mut entropy =
            VP8LBitEntropy { entropy: 123, sum: 45, nonzeros: 6, max_val: 78, nonzero_code: 9 };
        VP8LBitEntropyInit(&mut entropy);
        expect_eq!(entropy, expected_empty);

        entropy.sum = 99;
        VP8LBitsEntropyUnrefined(&[], &mut entropy);
        expect_eq!(entropy, expected_empty);

        VP8LBitsEntropyUnrefined(&[0, 0, 0], &mut entropy);
        expect_eq!(entropy, expected_empty);

        VP8LBitsEntropyUnrefined(&[0, 5, 0], &mut entropy);
        expect_eq!(
            entropy,
            VP8LBitEntropy { entropy: 0, sum: 5, nonzeros: 1, max_val: 5, nonzero_code: 1 }
        );

        // Expected: kSLog2Table[10] - (kSLog2Table[3] + kSLog2Table[5] + kSLog2Table[2])
        // = 278_663_526 - (39_886_887 + 97_388_723 + 16_777_216) = 124_610_700.
        VP8LBitsEntropyUnrefined(&[3, 5, 0, 2], &mut entropy);
        expect_eq!(
            entropy,
            VP8LBitEntropy {
                entropy: 124_610_700,
                sum: 10,
                nonzeros: 3,
                max_val: 5,
                nonzero_code: 3,
            }
        );

        // Unsigned sum wraps modulo 2^32 and matches C wrapping uint64_t subtraction.
        let expected_wrap =
            0u64.wrapping_sub(vp8l_fast_s_log2(u32::MAX).wrapping_add(vp8l_fast_s_log2(2)));
        VP8LBitsEntropyUnrefined(&[u32::MAX, 2], &mut entropy);
        expect_eq!(
            entropy,
            VP8LBitEntropy {
                entropy: expected_wrap,
                sum: 1,
                nonzeros: 2,
                max_val: u32::MAX,
                nonzero_code: 1,
            }
        );
        Ok(())
    }
}
