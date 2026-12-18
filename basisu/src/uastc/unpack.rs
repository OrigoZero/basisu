//! UASTC block unpack: decode a 128-bit UASTC block into structured form
//! (mode, transcoder hints, ASTC-style endpoints and weights), and from there
//! into 16 RGBA pixels.

use super::bise::astc_unquant;
use super::huff_modes::HUFF_MODES;
use super::partitions::{
    ASTC_BC7_COMMON_PARTITIONS2, ASTC_BC7_COMMON_PARTITIONS3, BC7_3_ASTC2_COMMON_PARTITIONS,
};
use super::patterns::{
    ASTC_BC7_PATTERN2_ANCHORS, ASTC_BC7_PATTERN3_ANCHORS, ASTC_BC7_PATTERNS2, ASTC_BC7_PATTERNS3,
    BC7_3_ASTC2_PATTERNS2, BC7_3_ASTC2_PATTERNS2_ANCHORS,
};
use super::tables::{
    ASTC_BISE_RANGE_TABLE, CEM, COMPS, ENDPOINT_RANGES, MODE_HUFF_CODES, PLANES, SUBSETS,
    TOTAL_HINT_BITS, WEIGHT_BITS, WEIGHT_RANGES,
};
use super::{TOTAL_UASTC_MODES, UASTC_MODE_INDEX_SOLID_COLOR};
use crate::bits128::BlockReader;
use crate::color::Color32;

/// All-zero anchor and partition pattern, used by single-subset modes.
static ZERO_PATTERN: [u8; 16] = [0; 16];

/// A decoded UASTC block in ASTC terms: the partition/CEM/plane setup plus the
/// unpacked (still quantized) endpoint and weight values.
#[derive(Clone, Copy)]
pub struct AstcBlockDesc {
    /// BISE range index of the weights.
    pub weight_range: i32,
    /// partition (subset) count, 1..=3.
    pub subsets: i32,
    /// ASTC partition pattern seed for multi-subset blocks.
    pub partition_seed: i32,
    /// color endpoint mode, shared by all subsets.
    pub cem: i32,
    /// dual-plane color component selector: which channel the second plane
    /// carries.
    pub ccs: i32,
    /// set when the mode uses two weight planes, in which case `ccs` names the
    /// channel driven by the second plane.
    pub dual_plane: bool,
    /// quantized endpoint values, subset-major, two per component.
    pub endpoints: [u8; 18],
    /// per-texel weights; two entries per texel when `dual_plane` is set.
    pub weights: [u8; 64],
}

// manual impl: [u8; 64] is too large for the derived Default.
impl Default for AstcBlockDesc {
    fn default() -> Self {
        Self {
            weight_range: 0,
            subsets: 0,
            partition_seed: 0,
            cem: 0,
            ccs: 0,
            dual_plane: false,
            endpoints: [0; 18],
            weights: [0; 64],
        }
    }
}

/// A fully parsed UASTC block: the ASTC-shaped payload plus the mode, the
/// solid color for solid-color blocks, and the encoder-written transcoder
/// hints (only meaningful when decoded with `read_hints`).
#[derive(Clone, Copy, Default)]
pub struct UnpackedUastcBlock {
    /// the ASTC-form payload: partition/CEM/plane setup, endpoints, and weights.
    pub astc: AstcBlockDesc,
    /// UASTC mode index; `UASTC_MODE_INDEX_SOLID_COLOR` marks a solid block.
    pub mode: u32,
    /// index into the shared BC7/ASTC partition pattern tables for
    /// multi-subset modes.
    pub common_pattern: u32,
    /// the block's RGBA color when `mode` is the solid-color mode.
    pub solid_color: Color32,
    /// hint flags selecting the fast BC1 transcode paths.
    pub bc1_hint0: bool,
    pub bc1_hint1: bool,
    /// ETC1 transcode hints: precomputed flip/diff bits, intensity tables, a
    /// selector bias, and (for solid blocks) a base color and selector.
    pub etc1_flip: bool,
    pub etc1_diff: bool,
    pub etc1_inten0: u32,
    pub etc1_inten1: u32,
    pub etc1_bias: u32,
    /// ETC2 EAC alpha transcode hints (modes with alpha only).
    pub etc2_hints: u32,
    pub etc1_selector: u32,
    pub etc1_r: u32,
    pub etc1_g: u32,
    pub etc1_b: u32,
}

/// Anchor texel indices and the 16-texel partition pattern for a multi-subset
/// mode. Single-subset modes get all-zero patterns (their only anchor is
/// texel 0 and no partition lookup happens).
fn get_anchor_indices(
    subsets: u32,
    mode: u32,
    common_pattern: u32,
) -> (&'static [u8], &'static [u8]) {
    if subsets >= 2 {
        if subsets == 3 {
            (
                &ASTC_BC7_PATTERN3_ANCHORS[common_pattern as usize],
                &ASTC_BC7_PATTERNS3[common_pattern as usize],
            )
        } else if mode == 7 {
            (
                &BC7_3_ASTC2_PATTERNS2_ANCHORS[common_pattern as usize],
                &BC7_3_ASTC2_PATTERNS2[common_pattern as usize],
            )
        } else {
            (
                &ASTC_BC7_PATTERN2_ANCHORS[common_pattern as usize],
                &ASTC_BC7_PATTERNS2[common_pattern as usize],
            )
        }
    } else {
        (&ZERO_PATTERN, &ZERO_PATTERN)
    }
}

/// Decode a 128-bit UASTC block into structured form. Returns `None` on an
/// invalid mode or out-of-range partition pattern. `read_hints` decodes the
/// transcoder hint fields instead of skipping over them. `blue_contract_check`
/// reorders endpoint pairs (inverting the affected weights to compensate) so
/// that an ASTC decoder will not apply blue contraction, which UASTC never
/// uses; pixel decode does not need it because the swap is lossless.
#[inline]
pub fn unpack_to_block(
    bytes: &[u8; 16],
    blue_contract_check: bool,
    read_hints: bool,
) -> Option<UnpackedUastcBlock> {
    let mut u = UnpackedUastcBlock::default();

    let mode = HUFF_MODES[(bytes[0] & 127) as usize] as u32;
    if mode >= TOTAL_UASTC_MODES as u32 {
        return None;
    }
    u.mode = mode;
    let mut r = BlockReader::new(bytes, MODE_HUFF_CODES[mode as usize][1]);

    if mode == UASTC_MODE_INDEX_SOLID_COLOR {
        let rgba = r.read(32);
        u.solid_color = Color32 {
            c: rgba.to_le_bytes(),
        };
        if read_hints {
            u.etc1_flip = false;
            u.etc1_diff = r.read(1) != 0;
            u.etc1_inten0 = r.read(3);
            u.etc1_inten1 = 0;
            u.etc1_selector = r.read(2);
            u.etc1_r = r.read(5);
            u.etc1_g = r.read(5);
            u.etc1_b = r.read(5);
            u.etc1_bias = 0;
            u.etc2_hints = 0;
        }
        return Some(u);
    }

    if read_hints {
        // a hint bit is present in the stream only for modes that carry it, so
        // the table check must short-circuit before any bit is consumed.
        u.bc1_hint0 = super::tables::HAS_BC1_HINT0[mode as usize] != 0 && r.read(1) != 0;
        u.bc1_hint1 = super::tables::HAS_BC1_HINT1[mode as usize] != 0 && r.read(1) != 0;
        u.etc1_flip = r.read(1) != 0;
        u.etc1_diff = r.read(1) != 0;
        u.etc1_inten0 = r.read(3);
        u.etc1_inten1 = r.read(3);
        u.etc1_bias = if super::tables::HAS_ETC1_BIAS[mode as usize] != 0 {
            r.read(5)
        } else {
            0
        };
        u.etc2_hints = if super::tables::HAS_ALPHA[mode as usize] != 0 {
            r.read(8)
        } else {
            0
        };
    } else {
        r.ofs += TOTAL_HINT_BITS[mode as usize] as u32;
    }

    let mut subsets = 1u32;
    match mode {
        2 | 4 | 7 | 9 | 16 => {
            u.common_pattern = r.read(5);
            subsets = 2;
        }
        3 => {
            u.common_pattern = r.read(4);
            subsets = 3;
        }
        _ => {}
    }

    let mut part_seed = 0u32;
    match mode {
        2 | 4 | 9 | 16 => {
            if u.common_pattern as usize >= ASTC_BC7_COMMON_PARTITIONS2.len() {
                return None;
            }
            part_seed = ASTC_BC7_COMMON_PARTITIONS2[u.common_pattern as usize].astc as u32;
        }
        3 => {
            if u.common_pattern as usize >= ASTC_BC7_COMMON_PARTITIONS3.len() {
                return None;
            }
            part_seed = ASTC_BC7_COMMON_PARTITIONS3[u.common_pattern as usize].astc as u32;
        }
        7 => {
            if u.common_pattern as usize >= BC7_3_ASTC2_COMMON_PARTITIONS.len() {
                return None;
            }
            part_seed = BC7_3_ASTC2_COMMON_PARTITIONS[u.common_pattern as usize].astc2 as u32;
        }
        _ => {}
    }

    let mut total_planes = 1u32;
    match mode {
        6 | 11 | 13 => {
            u.astc.ccs = r.read(2) as i32;
            total_planes = 2;
        }
        17 => {
            u.astc.ccs = 3;
            total_planes = 2;
        }
        _ => {}
    }
    u.astc.dual_plane = total_planes == 2;
    u.astc.subsets = subsets as i32;
    u.astc.partition_seed = part_seed as i32;

    let total_comps = COMPS[mode as usize] as u32;
    let weight_bits = WEIGHT_BITS[mode as usize] as u32;
    u.astc.weight_range = WEIGHT_RANGES[mode as usize] as i32;
    let total_values = total_comps * 2 * subsets;
    let endpoint_range = ENDPOINT_RANGES[mode as usize] as usize;
    u.astc.cem = CEM[mode as usize] as i32;

    let ep_bits = ASTC_BISE_RANGE_TABLE[endpoint_range][0] as u32;
    let ep_trits = ASTC_BISE_RANGE_TABLE[endpoint_range][1] as u32;
    let ep_quints = ASTC_BISE_RANGE_TABLE[endpoint_range][2] as u32;

    // BISE endpoint decode. The trit (base 3) parts of 5 values pack into one
    // 8-bit bundle, the quint (base 5) parts of 3 values into one 7-bit bundle;
    // each value's plain low bits are read separately below. A final partial
    // bundle is truncated to just the bits its remaining values need.
    if ep_trits != 0 {
        read_bise_endpoints::<5, 3>(&mut r, &mut u.astc.endpoints, total_values, ep_bits);
    } else if ep_quints != 0 {
        read_bise_endpoints::<3, 5>(&mut r, &mut u.astc.endpoints, total_values, ep_bits);
    } else {
        for i in 0..total_values as usize {
            u.astc.endpoints[i] = r.read(ep_bits) as u8;
        }
    }

    let (anchor_indices, partition_pattern) = get_anchor_indices(subsets, mode, u.common_pattern);

    // Weight decode. Anchor texels store one bit less: their weight's MSB is
    // zero by construction, as in BC7. Each weight is one field of the bits
    // after the endpoints, at an offset that depends only on its index, so the
    // fields are pulled out independently of one another.
    if mode == 18 {
        // mode 18 has 5-bit weights (16 * 5 - 1 = 79 bits), too wide for one
        // 64-bit window: texel 0 comes from the first, the rest from a window
        // that starts right after it.
        let first = r.peek64();
        u.astc.weights[0] = (first & 15) as u8;
        r.ofs += 4;
        let mut rest = r;
        // texels 1..=15 take 75 bits, more than one window holds: read them
        // as eight and then seven
        let lo = rest.peek64();
        for i in 0..8usize {
            u.astc.weights[1 + i] = ((lo >> (i * 5)) & 31) as u8;
        }
        rest.ofs += 40;
        let hi = rest.peek64();
        for i in 0..7usize {
            u.astc.weights[9 + i] = ((hi >> (i * 5)) & 31) as u8;
        }
    } else {
        // every other mode's weights fit in 64 bits.
        let bits = r.peek64();
        let b = weight_bits;
        let mask = (1u64 << b) - 1;
        let anchor_mask = (1u64 << (b - 1)) - 1;

        if total_planes == 2 {
            // texel 0's two weights are the anchors
            u.astc.weights[0] = (bits & anchor_mask) as u8;
            u.astc.weights[1] = ((bits >> (b - 1)) & anchor_mask) as u8;
            for i in 2..32u32 {
                u.astc.weights[i as usize] = ((bits >> (i * b - 2)) & mask) as u8;
            }
        } else if subsets == 1 {
            u.astc.weights[0] = (bits & anchor_mask) as u8;
            for i in 1..16u32 {
                u.astc.weights[i as usize] = ((bits >> (i * b - 1)) & mask) as u8;
            }
        } else {
            // a weight starts one bit earlier for each anchor before it
            let anchors = (1u32 << anchor_indices[0])
                | (1u32 << anchor_indices[1])
                | (1u32 << anchor_indices[2]);
            for i in 0..16u32 {
                let before = (anchors & ((1u32 << i) - 1)).count_ones();
                let m = if anchors >> i & 1 != 0 {
                    anchor_mask
                } else {
                    mask
                };
                u.astc.weights[i as usize] = ((bits >> (i * b - before)) & m) as u8;
            }
        }
    }

    if blue_contract_check && total_comps >= 3 {
        // an ASTC decoder blue-contracts a subset whose first endpoint has the
        // larger unquantized RGB sum; swap each component pair to restore
        // s0 <= s1 and invert that subset's weights so decoded colors are
        // unchanged (the weight ramps are symmetric).
        let unquant = &astc_unquant()[endpoint_range];
        let mut invert_subset = [false; 3];
        let mut any_flag = false;
        let tc = total_comps as usize;
        for si in 0..subsets as usize {
            let e = &u.astc.endpoints;
            let s0 = unquant[e[si * tc * 2] as usize].m_unquant as i32
                + unquant[e[si * tc * 2 + 2] as usize].m_unquant as i32
                + unquant[e[si * tc * 2 + 4] as usize].m_unquant as i32;
            let s1 = unquant[e[si * tc * 2 + 1] as usize].m_unquant as i32
                + unquant[e[si * tc * 2 + 3] as usize].m_unquant as i32
                + unquant[e[si * tc * 2 + 5] as usize].m_unquant as i32;
            if s1 < s0 {
                for c in 0..tc {
                    u.astc
                        .endpoints
                        .swap(si * tc * 2 + c * 2, si * tc * 2 + c * 2 + 1);
                }
                invert_subset[si] = true;
                any_flag = true;
            }
        }
        if any_flag {
            let weight_mask = ((1u32 << weight_bits) - 1) as u8;
            let tp = total_planes as usize;
            for (i, &subset) in partition_pattern.iter().enumerate().take(16) {
                if invert_subset[subset as usize] {
                    for p in 0..tp {
                        u.astc.weights[i * tp + p] = weight_mask - u.astc.weights[i * tp + p];
                    }
                }
            }
        }
    }

    Some(u)
}

/// Read `total_values` BISE endpoint values whose high parts are packed `PER`
/// to a bundle in base `BASE` (5 trits to 8 bits, or 3 quints to 7 bits),
/// each followed by `ep_bits` plain low bits. The bundles come first; a final
/// partial bundle holds just the bits its values need.
#[inline]
fn read_bise_endpoints<const PER: u32, const BASE: u32>(
    r: &mut BlockReader,
    endpoints: &mut [u8; 18],
    total_values: u32,
    ep_bits: u32,
) {
    let total_tqs = total_values.div_ceil(PER);
    let mut tq_values = [0u32; 8];
    for i in 0..total_tqs {
        let mut num_bits = if BASE == 3 { 8 } else { 7 };
        if i == total_tqs - 1 {
            let num_remaining = total_values - (total_tqs - 1) * PER;
            num_bits = if BASE == 3 {
                match num_remaining {
                    1 => 2,
                    2 => 4,
                    3 => 5,
                    4 => 7,
                    _ => num_bits,
                }
            } else {
                match num_remaining {
                    1 => 3,
                    2 => 5,
                    _ => num_bits,
                }
            };
        }
        tq_values[i as usize] = r.read(num_bits);
    }
    let (mut accum, mut accum_remaining, mut next_tq_index) = (0u32, 0u32, 0usize);
    for i in 0..total_values as usize {
        let value = r.read(ep_bits);
        if accum_remaining == 0 {
            accum = tq_values[next_tq_index];
            next_tq_index += 1;
            accum_remaining = PER;
        }
        let digit = accum % BASE;
        accum /= BASE;
        accum_remaining -= 1;
        endpoints[i] = (value | (digit << ep_bits)) as u8;
    }
}

/// Decode a structured block into its 16 RGBA pixels: unquantize the
/// endpoints, precompute each subset's interpolated color ramp, then look each
/// texel up by its partition subset and weight (per plane when dual-plane).
pub fn unpack_pixels(
    mode: u32,
    common_pattern: u32,
    solid_color: Color32,
    astc: &AstcBlockDesc,
    srgb: bool,
) -> [Color32; 16] {
    if mode == UASTC_MODE_INDEX_SOLID_COLOR {
        return [solid_color; 16];
    }

    let total_subsets = SUBSETS[mode as usize] as usize;
    let total_comps = (COMPS[mode as usize] as u32).min(4) as usize;
    let endpoint_range = ENDPOINT_RANGES[mode as usize] as usize;
    let total_planes = PLANES[mode as usize] as u32;
    let weight_bits = WEIGHT_BITS[mode as usize] as usize;
    let unquant = &astc_unquant()[endpoint_range];
    let uq = |i: usize| unquant[astc.endpoints[i] as usize].m_unquant;

    // Each subset's two RGBA endpoints. A luminance-alpha mode spreads its
    // luminance over red, green and blue; a mode without alpha holds 255,
    // which every weight interpolates to 255.
    let mut lo = [[255u8; 4]; 3];
    let mut hi = [[255u8; 4]; 3];
    for si in 0..total_subsets {
        let base = si * total_comps * 2;
        if total_comps == 2 {
            let (ll, lh, al, ah) = (uq(base), uq(base + 1), uq(base + 2), uq(base + 3));
            lo[si] = [ll, ll, ll, al];
            hi[si] = [lh, lh, lh, ah];
        } else {
            for ci in 0..total_comps {
                lo[si][ci] = uq(base + ci * 2);
                hi[si][ci] = uq(base + ci * 2 + 1);
            }
        }
    }

    // Each subset's color ramp: the RGBA color of every weight level.
    let levels = 1usize << weight_bits;
    let weights = &RAMP_WEIGHTS[weight_bits];
    let mut ramps = [[0u32; 32]; 3];
    for si in 0..total_subsets {
        for chunk in 0..levels.div_ceil(4) {
            let level_weights: &[u16; 4] = weights[chunk * 4..chunk * 4 + 4].try_into().unwrap();
            let colors = interpolate_4_levels(lo[si], hi[si], level_weights, srgb);
            for k in 0..4 {
                let c: [u8; 4] = colors[k * 4..k * 4 + 4].try_into().unwrap();
                ramps[si][chunk * 4 + k] = u32::from_le_bytes(c);
            }
        }
    }

    let mut pixels = [0u32; 16];
    if total_planes == 1 {
        if total_subsets == 1 {
            for (i, px) in pixels.iter_mut().enumerate() {
                *px = ramps[0][astc.weights[i] as usize];
            }
        } else {
            let partition_pattern: &[u8] = if total_subsets == 3 {
                &ASTC_BC7_PATTERNS3[common_pattern as usize]
            } else if mode == 7 {
                &BC7_3_ASTC2_PATTERNS2[common_pattern as usize]
            } else {
                &ASTC_BC7_PATTERNS2[common_pattern as usize]
            };
            for (i, px) in pixels.iter_mut().enumerate() {
                *px = ramps[partition_pattern[i] as usize][astc.weights[i] as usize];
            }
        }
    } else {
        // the second plane's weight drives channel `ccs`, the first plane's
        // the other three
        let second = 0xFFu32 << (8 * (astc.ccs as u32 & 3));
        for (i, px) in pixels.iter_mut().enumerate() {
            let first_plane = ramps[0][astc.weights[i * 2] as usize];
            let second_plane = ramps[0][astc.weights[i * 2 + 1] as usize];
            *px = (first_plane & !second) | (second_plane & second);
        }
    }
    pixels.map(|p| Color32 { c: p.to_le_bytes() })
}

/// The 0..=64 interpolation weights of each weight-bit count (1..=5), indexed
/// by the bit count, each padded with zeros to a whole number of four-level
/// chunks. The 1..3 bit ramps are shared by BC7 and ASTC; the 4 and 5 bit
/// ramps exist only in ASTC.
static RAMP_WEIGHTS: [[u16; 32]; 6] = {
    let mut t = [[0u16; 32]; 6];
    let sets: [&[u16]; 6] = [
        &[],
        &[0, 64],
        &[0, 21, 43, 64],
        &[0, 9, 18, 27, 37, 46, 55, 64],
        &[0, 4, 8, 12, 17, 21, 25, 29, 35, 39, 43, 47, 52, 56, 60, 64],
        &[
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 36, 38, 40, 42, 44, 46,
            48, 50, 52, 54, 56, 58, 60, 62, 64,
        ],
    ];
    let mut b = 0;
    while b < 6 {
        let mut i = 0;
        while i < sets[b].len() {
            t[b][i] = sets[b][i];
            i += 1;
        }
        b += 1;
    }
    t
};

/// Four levels of a color ramp between the 8-bit RGBA endpoints `lo` and
/// `hi`: the sixteen bytes are the four levels' RGBA colors in turn, level
/// `k` interpolated by `weights[k]` (0..=64).
///
/// Each channel follows the ASTC decode: both endpoints expand to 16 bits
/// (sRGB as `v << 8 | 0x80`, linear as `v << 8 | v`), the lerp
/// `(l16 * (64 - w) + h16 * w + 32) >> 6` rounds, and its top 8 bits are the
/// result. Written in 16-bit lanes so the sixteen channels are one vector
/// operation where the target has one: with `a = lo * (64 - w) + hi * w`
/// (at most 16,320), the expanded sum is `256 * a + b` where `b` is
/// `a + 32` (linear) or `128 * 64 + 32` (sRGB), and its top bits
/// `(256 * a + b) >> 14` are `(a >> 6) + (((a & 63) << 8) + b) >> 14`, every
/// term of which fits 16 bits.
#[inline(always)]
fn interpolate_4_levels(lo: [u8; 4], hi: [u8; 4], weights: &[u16; 4], srgb: bool) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (j, o) in out.iter_mut().enumerate() {
        let l = u16::from(lo[j & 3]);
        let h = u16::from(hi[j & 3]);
        let w = weights[j >> 2];
        let a = l * (64 - w) + h * w;
        let b = if srgb { 128 * 64 + 32 } else { a + 32 };
        let t = ((a & 63) << 8) + b;
        *o = ((a >> 6) + (t >> 14)) as u8;
    }
    out
}

/// Decode a 128-bit UASTC block straight to 16 RGBA pixels. Hints are skipped
/// and no blue-contract reordering is applied; neither affects pixel output.
pub fn unpack_uastc(bytes: &[u8; 16], srgb: bool) -> Option<[Color32; 16]> {
    let u = unpack_to_block(bytes, false, false)?;
    Some(unpack_pixels(
        u.mode,
        u.common_pattern,
        u.solid_color,
        &u.astc,
        srgb,
    ))
}
