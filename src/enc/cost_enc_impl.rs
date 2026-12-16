// Copyright 2026 Google LLC
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd
// -----------------------------------------------------------------------------
//
//! Cost tables for level and modes

use crate::dec::{NUM_BANDS, NUM_BMODES, NUM_CTX, NUM_PROBAS, NUM_TYPES};
use crate::dsp::{VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS};
use crate::enc::{
    vp8_bit_cost, vp8_iterator_nz_to_bytes, vp8_record_stats, ProbaArray, ProbaT, VP8EncIterator,
    VP8EncProba, VP8Encoder, VP8ModeScore, VP8Residual, MAX_LEVEL, MAX_VARIABLE_LEVEL,
};
use libc::c_int;

//------------------------------------------------------------------------------
// Level cost tables

/// For each given level, the following table gives the pattern of contexts to
/// use for coding it (in [][0]) as well as the bit value to use for each
/// context (in [][1]).
const VP8_LEVEL_CODES: [[u16; 2]; MAX_VARIABLE_LEVEL] = [
    [0x001, 0x000],
    [0x007, 0x001],
    [0x00f, 0x005],
    [0x00f, 0x00d],
    [0x033, 0x003],
    [0x033, 0x003],
    [0x033, 0x023],
    [0x033, 0x023],
    [0x033, 0x023],
    [0x033, 0x023],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x013],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x0d3, 0x093],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x053],
    [0x153, 0x153],
];

#[allow(dead_code)]
fn variable_level_cost(level: c_int, probas: &[u8]) -> c_int {
    let mut pattern = VP8_LEVEL_CODES[level as usize - 1][0];
    let mut bits = VP8_LEVEL_CODES[level as usize - 1][1];
    let mut cost = 0;
    let mut i = 2;
    while pattern != 0 {
        if (pattern & 1) != 0 {
            cost += vp8_bit_cost((bits & 1) as c_int, probas[i]);
        }
        bits >>= 1;
        pattern >>= 1;
        i += 1
    }
    cost
}

//------------------------------------------------------------------------------
// Pre-calc level costs once for all

/// Level cost calculations
pub unsafe fn vp8_calculate_level_costs(proba: *mut VP8EncProba) {
    unsafe {
        if (*proba).dirty == 0 {
            return; // nothing to do.
        }

        for ctype in 0..NUM_TYPES as usize {
            for band in 0..NUM_BANDS as usize {
                for ctx in 0..NUM_CTX as usize {
                    let p = (*proba).coeffs[ctype][band][ctx];
                    let table = &mut (*proba).level_cost[ctype][band][ctx];
                    let cost0 = if ctx > 0 { vp8_bit_cost(1, p[0]) } else { 0 };
                    let cost_base = vp8_bit_cost(1, p[1]) + cost0;
                    table[0] = (vp8_bit_cost(0, p[1]) + cost0) as u16;

                    // Compute the 10 unique variable-cost tree leaves directly instead of
                    // looping over all 67 levels.
                    table[1] = (cost_base + vp8_bit_cost(0, p[2])) as u16;
                    let c2 = cost_base + vp8_bit_cost(1, p[2]);

                    let c3_0 = c2 + vp8_bit_cost(0, p[3]);
                    table[2] = (c3_0 + vp8_bit_cost(0, p[4])) as u16;
                    let c4_1 = c3_0 + vp8_bit_cost(1, p[4]);
                    table[3] = (c4_1 + vp8_bit_cost(0, p[5])) as u16;
                    table[4] = (c4_1 + vp8_bit_cost(1, p[5])) as u16;

                    let c3_1 = c2 + vp8_bit_cost(1, p[3]);
                    let c6_0 = c3_1 + vp8_bit_cost(0, p[6]);
                    let v5_6 = (c6_0 + vp8_bit_cost(0, p[7])) as u16;
                    table[5] = v5_6;
                    table[6] = v5_6;
                    let v7_10 = (c6_0 + vp8_bit_cost(1, p[7])) as u16;
                    table[7..=10].fill(v7_10);

                    let c6_1 = c3_1 + vp8_bit_cost(1, p[6]);
                    let c8_0 = c6_1 + vp8_bit_cost(0, p[8]);
                    let v11_18 = (c8_0 + vp8_bit_cost(0, p[9])) as u16;
                    table[11..=18].fill(v11_18);
                    let v19_34 = (c8_0 + vp8_bit_cost(1, p[9])) as u16;
                    table[19..=34].fill(v19_34);

                    let c8_1 = c6_1 + vp8_bit_cost(1, p[8]);
                    let v35_66 = (c8_1 + vp8_bit_cost(0, p[10])) as u16;
                    table[35..=66].fill(v35_66);
                    table[67] = (c8_1 + vp8_bit_cost(1, p[10])) as u16;
                    // Starting at level 67 and up, the variable part of the cost is
                    // actually constant.
                }
            }
            for n in 0..16 {
                // replicate bands. We don't need to sentinel.
                let band = VP8_ENC_BANDS[n] as usize;
                for ctx in 0..NUM_CTX as usize {
                    (*proba).remapped_costs[ctype][n][ctx] =
                        (*proba).level_cost[ctype][band][ctx].as_mut_ptr();
                }
            }
        }
        (*proba).dirty = 0;
    }
}

//------------------------------------------------------------------------------
// Mode cost tables.

/// These are the fixed probabilities (in the coding trees) turned into bit-cost
/// by calling vp8_bit_cost().
pub static VP8FixedCostsUV: [u16; 4] = [302, 984, 439, 642];
/// note: these values include the fixed vp8_bit_cost(1, 145) mode selection cost.
pub static VP8FixedCostsI16: [u16; 4] = [663, 919, 872, 919];
pub static VP8FixedCostsI4: [[[u16; NUM_BMODES as usize]; NUM_BMODES as usize];
    NUM_BMODES as usize] = [
    [
        [40, 1151, 1723, 1874, 2103, 2019, 1628, 1777, 2226, 2137],
        [192, 469, 1296, 1308, 1849, 1794, 1781, 1703, 1713, 1522],
        [142, 910, 762, 1684, 1849, 1576, 1460, 1305, 1801, 1657],
        [559, 641, 1370, 421, 1182, 1569, 1612, 1725, 863, 1007],
        [299, 1059, 1256, 1108, 636, 1068, 1581, 1883, 869, 1142],
        [277, 1111, 707, 1362, 1089, 672, 1603, 1541, 1545, 1291],
        [214, 781, 1609, 1303, 1632, 2229, 726, 1560, 1713, 918],
        [152, 1037, 1046, 1759, 1983, 2174, 1358, 742, 1740, 1390],
        [512, 1046, 1420, 753, 752, 1297, 1486, 1613, 460, 1207],
        [424, 827, 1362, 719, 1462, 1202, 1199, 1476, 1199, 538],
    ],
    [
        [240, 402, 1134, 1491, 1659, 1505, 1517, 1555, 1979, 2099],
        [467, 242, 960, 1232, 1714, 1620, 1834, 1570, 1676, 1391],
        [500, 455, 463, 1507, 1699, 1282, 1564, 982, 2114, 2114],
        [672, 643, 1372, 331, 1589, 1667, 1453, 1938, 996, 876],
        [458, 783, 1037, 911, 738, 968, 1165, 1518, 859, 1033],
        [504, 815, 504, 1139, 1219, 719, 1506, 1085, 1268, 1268],
        [333, 630, 1445, 1239, 1883, 3672, 799, 1548, 1865, 598],
        [399, 644, 746, 1342, 1856, 1350, 1493, 613, 1855, 1015],
        [622, 749, 1205, 608, 1066, 1408, 1290, 1406, 546, 971],
        [500, 753, 1041, 668, 1230, 1617, 1297, 1425, 1383, 523],
    ],
    [
        [394, 553, 523, 1502, 1536, 981, 1608, 1142, 1666, 2181],
        [655, 430, 375, 1411, 1861, 1220, 1677, 1135, 1978, 1553],
        [690, 640, 245, 1954, 2070, 1194, 1528, 982, 1972, 2232],
        [559, 834, 741, 867, 1131, 980, 1225, 852, 1092, 784],
        [690, 875, 516, 959, 673, 894, 1056, 1190, 1528, 1126],
        [740, 951, 384, 1277, 1177, 492, 1579, 1155, 1846, 1513],
        [323, 775, 1062, 1776, 3062, 1274, 813, 1188, 1372, 655],
        [488, 971, 484, 1767, 1515, 1775, 1115, 503, 1539, 1461],
        [740, 1006, 998, 709, 851, 1230, 1337, 788, 741, 721],
        [522, 1073, 573, 1045, 1346, 887, 1046, 1146, 1203, 697],
    ],
    [
        [105, 864, 1442, 1009, 1934, 1840, 1519, 1920, 1673, 1579],
        [534, 305, 1193, 683, 1388, 2164, 1802, 1894, 1264, 1170],
        [305, 518, 877, 1108, 1426, 3215, 1425, 1064, 1320, 1242],
        [683, 732, 1927, 257, 1493, 2048, 1858, 1552, 1055, 947],
        [394, 814, 1024, 660, 959, 1556, 1282, 1289, 893, 1047],
        [528, 615, 996, 940, 1201, 635, 1094, 2515, 803, 1358],
        [347, 614, 1609, 1187, 3133, 1345, 1007, 1339, 1017, 667],
        [218, 740, 878, 1605, 3650, 3650, 1345, 758, 1357, 1617],
        [672, 750, 1541, 558, 1257, 1599, 1870, 2135, 402, 1087],
        [592, 684, 1161, 430, 1092, 1497, 1475, 1489, 1095, 822],
    ],
    [
        [228, 1056, 1059, 1368, 752, 982, 1512, 1518, 987, 1782],
        [494, 514, 818, 942, 965, 892, 1610, 1356, 1048, 1363],
        [512, 648, 591, 1042, 761, 991, 1196, 1454, 1309, 1463],
        [683, 749, 1043, 676, 841, 1396, 1133, 1138, 654, 939],
        [622, 1101, 1126, 994, 361, 1077, 1203, 1318, 877, 1219],
        [631, 1068, 857, 1650, 651, 477, 1650, 1419, 828, 1170],
        [555, 727, 1068, 1335, 3127, 1339, 820, 1331, 1077, 429],
        [504, 879, 624, 1398, 889, 889, 1392, 808, 891, 1406],
        [683, 1602, 1289, 977, 578, 983, 1280, 1708, 406, 1122],
        [399, 865, 1433, 1070, 1072, 764, 968, 1477, 1223, 678],
    ],
    [
        [333, 760, 935, 1638, 1010, 529, 1646, 1410, 1472, 2219],
        [512, 494, 750, 1160, 1215, 610, 1870, 1868, 1628, 1169],
        [572, 646, 492, 1934, 1208, 603, 1580, 1099, 1398, 1995],
        [786, 789, 942, 581, 1018, 951, 1599, 1207, 731, 768],
        [690, 1015, 672, 1078, 582, 504, 1693, 1438, 1108, 2897],
        [768, 1267, 571, 2005, 1243, 244, 2881, 1380, 1786, 1453],
        [452, 899, 1293, 903, 1311, 3100, 465, 1311, 1319, 813],
        [394, 927, 942, 1103, 1358, 1104, 946, 593, 1363, 1109],
        [559, 1005, 1007, 1016, 658, 1173, 1021, 1164, 623, 1028],
        [564, 796, 632, 1005, 1014, 863, 2316, 1268, 938, 764],
    ],
    [
        [266, 606, 1098, 1228, 1497, 1243, 948, 1030, 1734, 1461],
        [366, 585, 901, 1060, 1407, 1247, 876, 1134, 1620, 1054],
        [452, 565, 542, 1729, 1479, 1479, 1016, 886, 2938, 1150],
        [555, 1088, 1533, 950, 1354, 895, 834, 1019, 1021, 496],
        [704, 815, 1193, 971, 973, 640, 1217, 2214, 832, 578],
        [672, 1245, 579, 871, 875, 774, 872, 1273, 1027, 949],
        [296, 1134, 2050, 1784, 1636, 3425, 442, 1550, 2076, 722],
        [342, 982, 1259, 1846, 1848, 1848, 622, 568, 1847, 1052],
        [555, 1064, 1304, 828, 746, 1343, 1075, 1329, 1078, 494],
        [288, 1167, 1285, 1174, 1639, 1639, 833, 2254, 1304, 509],
    ],
    [
        [342, 719, 767, 1866, 1757, 1270, 1246, 550, 1746, 2151],
        [483, 653, 694, 1509, 1459, 1410, 1218, 507, 1914, 1266],
        [488, 757, 447, 2979, 1813, 1268, 1654, 539, 1849, 2109],
        [522, 1097, 1085, 851, 1365, 1111, 851, 901, 961, 605],
        [709, 716, 841, 728, 736, 945, 941, 862, 2845, 1057],
        [512, 1323, 500, 1336, 1083, 681, 1342, 717, 1604, 1350],
        [452, 1155, 1372, 1900, 1501, 3290, 311, 944, 1919, 922],
        [403, 1520, 977, 2132, 1733, 3522, 1076, 276, 3335, 1547],
        [559, 1374, 1101, 615, 673, 2462, 974, 795, 984, 984],
        [547, 1122, 1062, 812, 1410, 951, 1140, 622, 1268, 651],
    ],
    [
        [165, 982, 1235, 938, 1334, 1366, 1659, 1578, 964, 1612],
        [592, 422, 925, 847, 1139, 1112, 1387, 2036, 861, 1041],
        [403, 837, 732, 770, 941, 1658, 1250, 809, 1407, 1407],
        [896, 874, 1071, 381, 1568, 1722, 1437, 2192, 480, 1035],
        [640, 1098, 1012, 1032, 684, 1382, 1581, 2106, 416, 865],
        [559, 1005, 819, 914, 710, 770, 1418, 920, 838, 1435],
        [415, 1258, 1245, 870, 1278, 3067, 770, 1021, 1287, 522],
        [406, 990, 601, 1009, 1265, 1265, 1267, 759, 1017, 1277],
        [968, 1182, 1329, 788, 1032, 1292, 1705, 1714, 203, 1403],
        [732, 877, 1279, 471, 901, 1161, 1545, 1294, 755, 755],
    ],
    [
        [111, 931, 1378, 1185, 1933, 1648, 1148, 1714, 1873, 1307],
        [406, 414, 1030, 1023, 1910, 1404, 1313, 1647, 1509, 793],
        [342, 640, 575, 1088, 1241, 1349, 1161, 1350, 1756, 1502],
        [559, 766, 1185, 357, 1682, 1428, 1329, 1897, 1219, 802],
        [473, 909, 1164, 771, 719, 2508, 1427, 1432, 722, 782],
        [342, 892, 785, 1145, 1150, 794, 1296, 1550, 973, 1057],
        [208, 1036, 1326, 1343, 1606, 3395, 815, 1455, 1618, 712],
        [228, 928, 890, 1046, 3499, 1711, 994, 829, 1720, 1318],
        [768, 724, 1058, 636, 991, 1075, 1319, 1324, 616, 825],
        [305, 1167, 1358, 899, 1587, 1587, 987, 1988, 1332, 501],
    ],
];

//------------------------------------------------------------------------------
// helper functions for residuals struct VP8Residual.

pub unsafe fn vp8_init_residual(
    first: c_int,
    coeff_type: c_int,
    enc: *mut VP8Encoder,
    res: *mut VP8Residual,
) {
    unsafe {
        (*res).coeff_type = coeff_type;
        (*res).prob = (*enc).proba.coeffs[coeff_type as usize].as_mut_ptr();
        (*res).stats = (*enc).proba.stats[coeff_type as usize].as_mut_ptr();
        (*res).costs = (*enc).proba.remapped_costs[coeff_type as usize].as_mut_ptr();
        (*res).first = first;
    }
}

//------------------------------------------------------------------------------
// Mode costs

/// Fast residual cost calculation when the caller already verified `coeffs` is non-zero
/// and computed `last` via SIMD bitmask/LZCNT.
#[inline(always)]
pub(crate) unsafe fn residual_cost_block_known_last<const FIRST: usize>(
    ctx0: usize,
    coeffs: *const i16,
    last: usize,
    prob: *const ProbaArray,
    costs: *const [*mut u16; NUM_CTX as usize],
) -> c_int {
    unsafe {
        let p0 = *(*prob.add(FIRST)).get_unchecked(ctx0).get_unchecked(0);
        let mut cost = if ctx0 == 0 { vp8_bit_cost(1, p0) } else { 0 };
        let mut t = *(*costs.add(FIRST)).get_unchecked(ctx0);
        let mut n = FIRST;
        while n < last {
            let v = (*coeffs.add(n)).unsigned_abs() as usize;
            let clamped = v.min(MAX_VARIABLE_LEVEL);
            let flevel = v.min(MAX_LEVEL);
            cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int
                + *t.add(clamped) as c_int;
            let ctx = v.min(2);
            n += 1;
            t = *(*costs.add(n)).get_unchecked(ctx);
        }
        let v = (*coeffs.add(last)).unsigned_abs() as usize;
        let clamped = v.min(MAX_VARIABLE_LEVEL);
        let flevel = v.min(MAX_LEVEL);
        cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int + *t.add(clamped) as c_int;
        if last < 15 {
            let b = usize::from(*VP8_ENC_BANDS.get_unchecked(last + 1));
            let ctx = if v == 1 { 1 } else { 2 };
            let last_p0 = *(*prob.add(b)).get_unchecked(ctx).get_unchecked(0);
            cost += vp8_bit_cost(0, last_p0);
        }
        cost
    }
}

/// Fused single-pass residual cost calculation: finds the last non-zero coefficient and
/// accumulates the exact VP8 residual bit cost without VP8Residual setup, indirect dispatch,
/// or stack-spill STLF stalls. Returns `(cost, is_nonzero)`.
#[inline(always)]
unsafe fn residual_cost_block<const FIRST: usize>(
    ctx0: usize,
    coeffs: *const i16,
    prob: *const ProbaArray,
    costs: *const [*mut u16; NUM_CTX as usize],
) -> (c_int, c_int) {
    unsafe {
        let p0 = *(*prob.add(FIRST)).get_unchecked(ctx0).get_unchecked(0);
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        let last = {
            use std::arch::x86_64::{
                __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_packs_epi16,
                _mm_setzero_si128,
            };
            let c0 = _mm_loadu_si128(coeffs.cast::<__m128i>());
            let c1 = _mm_loadu_si128(coeffs.add(8).cast::<__m128i>());
            let zero = _mm_setzero_si128();
            let m0 = _mm_packs_epi16(c0, c1);
            let m1 = _mm_cmpeq_epi8(m0, zero);
            let mask = 0x0000ffffu32 ^ (_mm_movemask_epi8(m1) as u32);
            if mask == 0 {
                return (vp8_bit_cost(0, p0), 0);
            }
            (31 - mask.leading_zeros()) as usize
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let last = {
            use std::arch::aarch64::{
                vceqzq_s16, vcombine_u8, vget_lane_u64, vld1q_s16, vmovn_u16, vmvnq_u8,
                vreinterpret_u64_u8, vreinterpretq_u16_u8, vshrn_n_u16,
            };
            let c0 = vld1q_s16(coeffs);
            let c1 = vld1q_s16(coeffs.add(8));
            let eq = vcombine_u8(vmovn_u16(vceqzq_s16(c0)), vmovn_u16(vceqzq_s16(c1)));
            let nz = vmvnq_u8(eq);
            let mut mask64 =
                vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(nz))));
            if FIRST == 1 {
                mask64 &= !0xfu64;
            }
            if mask64 == 0 {
                return (vp8_bit_cost(0, p0), 0);
            }
            ((63 - mask64.leading_zeros()) >> 2) as usize
        };
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        let last = {
            let mut l: c_int = -1;
            let mut i = 15isize;
            while i >= FIRST as isize {
                if *coeffs.offset(i) != 0 {
                    l = i as c_int;
                    break;
                }
                i -= 1;
            }
            if l < 0 {
                return (vp8_bit_cost(0, p0), 0);
            }
            l as usize
        };

        let mut cost = if ctx0 == 0 { vp8_bit_cost(1, p0) } else { 0 };
        let mut t = *(*costs.add(FIRST)).get_unchecked(ctx0);
        let mut n = FIRST;
        while n < last {
            let v = (*coeffs.add(n)).unsigned_abs() as usize;
            let clamped = v.min(MAX_VARIABLE_LEVEL);
            let flevel = v.min(MAX_LEVEL);
            cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int
                + *t.add(clamped) as c_int;
            let ctx = v.min(2);
            n += 1;
            t = *(*costs.add(n)).get_unchecked(ctx);
        }
        let v = (*coeffs.add(last)).unsigned_abs() as usize;
        let clamped = v.min(MAX_VARIABLE_LEVEL);
        let flevel = v.min(MAX_LEVEL);
        cost += *VP8_LEVEL_FIXED_COSTS.get_unchecked(flevel) as c_int + *t.add(clamped) as c_int;
        if last < 15 {
            let b = usize::from(*VP8_ENC_BANDS.get_unchecked(last + 1));
            let ctx = if v == 1 { 1 } else { 2 };
            let last_p0 = *(*prob.add(b)).get_unchecked(ctx).get_unchecked(0);
            cost += vp8_bit_cost(0, last_p0);
        }
        (cost, 1)
    }
}

/// Rate calculation
#[inline(always)]
pub unsafe fn vp8_get_cost_luma4(it: *mut VP8EncIterator, levels: *const i16) -> c_int {
    unsafe {
        let x = ((*it).i4 & 3) as usize;
        let y = ((*it).i4 >> 2) as usize;
        let enc = (*it).enc;
        let prob = (*enc).proba.coeffs[3].as_ptr();
        let costs = (*enc).proba.remapped_costs[3].as_ptr();
        let ctx = ((*it).top_nz[x] + (*it).left_nz[y]) as usize;
        residual_cost_block::<0>(ctx, levels, prob, costs).0
    }
}

/// Rate calculation
pub unsafe fn vp8_get_cost_luma16(it: *mut VP8EncIterator, rd: *const VP8ModeScore) -> c_int {
    unsafe {
        let enc = (*it).enc;
        vp8_iterator_nz_to_bytes(it); // re-import the non-zero context

        // DC
        let dc_prob = (*enc).proba.coeffs[1].as_ptr();
        let dc_costs = (*enc).proba.remapped_costs[1].as_ptr();
        let dc_ctx = ((*it).top_nz[8] + (*it).left_nz[8]) as usize;
        let mut r = residual_cost_block::<0>(dc_ctx, (*rd).y_dc_levels.as_ptr(), dc_prob, dc_costs).0;

        // AC
        let ac_prob = (*enc).proba.coeffs[0].as_ptr();
        let ac_costs = (*enc).proba.remapped_costs[0].as_ptr();
        let mut top_nz = [(*it).top_nz[0], (*it).top_nz[1], (*it).top_nz[2], (*it).top_nz[3]];
        for y in 0..4 {
            let mut left = (*it).left_nz[y];
            for x in 0..4 {
                let ctx = (top_nz[x] + left) as usize;
                let (c, nz) = residual_cost_block::<1>(
                    ctx,
                    (*rd).y_ac_levels[x + y * 4].as_ptr(),
                    ac_prob,
                    ac_costs,
                );
                r += c;
                top_nz[x] = nz;
                left = nz;
            }
            (*it).left_nz[y] = left;
        }
        (*it).top_nz[0] = top_nz[0];
        (*it).top_nz[1] = top_nz[1];
        (*it).top_nz[2] = top_nz[2];
        (*it).top_nz[3] = top_nz[3];
        r
    }
}

/// Rate calculation
pub unsafe fn vp8_get_cost_uv(it: *mut VP8EncIterator, rd: *const VP8ModeScore) -> c_int {
    unsafe {
        let enc = (*it).enc;
        vp8_iterator_nz_to_bytes(it); // re-import the non-zero context
        let uv_prob = (*enc).proba.coeffs[2].as_ptr();
        let uv_costs = (*enc).proba.remapped_costs[2].as_ptr();
        let mut r = 0;

        for ch in (0..=2).step_by(2) {
            let mut top0 = (*it).top_nz[4 + ch];
            let mut top1 = (*it).top_nz[4 + ch + 1];
            for y in 0..2 {
                let mut left = (*it).left_nz[4 + ch + y];
                let base = ch * 2 + y * 2;
                let (c0, nz0) = residual_cost_block::<0>(
                    (top0 + left) as usize,
                    (*rd).uv_levels[base].as_ptr(),
                    uv_prob,
                    uv_costs,
                );
                r += c0;
                top0 = nz0;
                left = nz0;

                let (c1, nz1) = residual_cost_block::<0>(
                    (top1 + left) as usize,
                    (*rd).uv_levels[base + 1].as_ptr(),
                    uv_prob,
                    uv_costs,
                );
                r += c1;
                top1 = nz1;
                (*it).left_nz[4 + ch + y] = nz1;
            }
            (*it).top_nz[4 + ch] = top0;
            (*it).top_nz[4 + ch + 1] = top1;
        }
        r
    }
}

//------------------------------------------------------------------------------
// Recording of token probabilities.

/// We keep the table-free variant around for reference, in case.
const USE_LEVEL_CODE_TABLE: bool = true;

/// Simulate block coding, but only record statistics.
/// Note: no need to record the fixed probas.
pub unsafe fn vp8_record_coeffs(ctx: c_int, res: *const VP8Residual) -> c_int {
    unsafe {
        let mut n = (*res).first;
        // should be stats[VP8_ENC_BANDS[n]], but it's equivalent for n=0 or 1
        let mut s = (*(*res).stats.add(n as usize))[ctx as usize].as_mut_ptr();
        if (*res).last < 0 {
            vp8_record_stats(0, s.add(0));
            return 0;
        }
        while n <= (*res).last {
            let mut v = 0;
            vp8_record_stats(1, s.add(0)); // order of record doesn't matter
            loop {
                v = *(*res).coeffs.add(n as usize);
                n += 1;
                if v != 0 {
                    break;
                }
                vp8_record_stats(0, s.add(1));
                s = (*(*res).stats.add(VP8_ENC_BANDS[n as usize] as usize))[0].as_mut_ptr();
            }
            vp8_record_stats(1, s.add(1));
            if vp8_record_stats((2 < v.wrapping_add(1) as u32) as c_int, s.add(2)) == 0 {
                // v = -1 or 1
                s = (*(*res).stats.add(VP8_ENC_BANDS[n as usize] as usize))[1].as_mut_ptr();
            } else {
                v = v.abs();
                if !USE_LEVEL_CODE_TABLE {
                    if vp8_record_stats((v > 4) as c_int, s.add(3)) == 0 {
                        if vp8_record_stats((v != 2) as c_int, s.add(4)) != 0 {
                            vp8_record_stats((v == 4) as c_int, s.add(5));
                        }
                    } else if vp8_record_stats((v > 10) as c_int, s.add(6)) == 0 {
                        vp8_record_stats((v > 6) as c_int, s.add(7));
                    } else if vp8_record_stats((v >= 3 + (8 << 2)) as c_int, s.add(8)) == 0 {
                        vp8_record_stats((v >= 3 + (8 << 1)) as c_int, s.add(9));
                    } else {
                        vp8_record_stats((v >= 3 + (8 << 3)) as c_int, s.add(10));
                    }
                } else {
                    if (v > MAX_VARIABLE_LEVEL as i16) {
                        v = MAX_VARIABLE_LEVEL as i16;
                    }

                    {
                        let bits = VP8_LEVEL_CODES[v as usize - 1][1];
                        let mut pattern = VP8_LEVEL_CODES[v as usize - 1][0] >> 1;
                        let mut i = 0;
                        while pattern != 0 {
                            let mask = 2 << i;
                            if (pattern & 1) != 0 {
                                vp8_record_stats(((bits & mask) != 0) as c_int, s.add(3 + i));
                            }
                            i += 1;
                            pattern >>= 1;
                        }
                    }
                }
                s = (*(*res).stats.add(VP8_ENC_BANDS[n as usize] as usize))[2].as_mut_ptr();
            }
        }
        if (n < 16) {
            vp8_record_stats(0, s.add(0));
        }
        1
    }
}

//------------------------------------------------------------------------------

// This test module is added as a part of the Rust port.
#[cfg(test)]
mod tests {
    use super::{variable_level_cost, VP8_LEVEL_CODES};
    use googletest::prelude::*;
    use crate::enc::{vp8_calculate_level_costs, VP8EncProba};
    use std::mem::MaybeUninit;

    #[gtest]
    fn test_variable_level_cost() {
        let probas: [u8; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        expect_eq!(variable_level_cost(1, &probas), 1536);
        expect_eq!(variable_level_cost(2, &probas), 2951);
        expect_eq!(variable_level_cost(10, &probas), 1311);
        expect_eq!(variable_level_cost(67, &probas), 64);
    }

    #[gtest]
    fn test_vp8_calculate_level_costs() {
        let mut proba: VP8EncProba = unsafe { MaybeUninit::zeroed().assume_init() };
        proba.dirty = 1;
        unsafe {
            vp8_calculate_level_costs(&mut proba);
        }
        expect_eq!(proba.dirty, 0);
    }

    #[gtest]
    fn test_vp8_calculate_level_costs_not_dirty() {
        let mut proba: VP8EncProba = unsafe { MaybeUninit::zeroed().assume_init() };
        proba.dirty = 0;
        unsafe { vp8_calculate_level_costs(&mut proba) };
        expect_eq!(proba.dirty, 0);
    }
}
