//! UASTC to ASTC 4x4 transcode: repack a decoded UASTC block as a physical
//! ASTC block. Includes the BISE (bounded integer sequence encoding) encode
//! path and the LSB-first bit writers it needs; the inverse of the BISE decode
//! in `bise.rs`.

use super::astc_pack_tables::{ASTC_QUINT_ENCODE, ASTC_TRIT_ENCODE};
use super::tables::{ASTC_BISE_RANGE_TABLE, ENDPOINT_RANGES};
use super::unpack::unpack_to_block;
use super::{TOTAL_UASTC_MODES, UASTC_MODE_INDEX_SOLID_COLOR};
use crate::bits128::BlockWriter;

/// Width of the leading ASTC block-mode field; the config fields that follow
/// start at this bit offset.
const ASTC_BLOCK_MODE_BITS: i32 = 11;
/// Width of the partition-count field (number of subsets minus one).
const ASTC_PART_BITS: u32 = 2;
/// Width of the color endpoint mode field for the single-subset case.
const ASTC_CEM_BITS: u32 = 4;
/// Width of the partition seed for the multi-subset case.
const ASTC_PARTITION_INDEX_BITS: u32 = 10;
/// Width of the dual-plane color component selector.
const ASTC_CCS_BITS: u32 = 2;

/// Precomputed 11-bit ASTC block-mode field per UASTC mode. Mode 8 (solid
/// color) has none: it packs as a void-extent block instead.
static MODE_ASTC_BLOCK_MODE: [u32; TOTAL_UASTC_MODES] = [
    0x242, 0x42, 0x53, 0x42, 0x42, 0x53, 0x442, 0x42, 0, 0x42, 0x242, 0x442, 0x53, 0x441, 0x42,
    0x242, 0x42, 0x442, 0x253,
];

/// The inclusive `[low, high]` bit range of `bits`, shifted down to bit 0.
#[inline]
fn extract_bits(bits: u32, low: i32, high: i32) -> u32 {
    (bits >> low) & ((1 << (high - low + 1)) - 1)
}

/// Write `total_bits` of `value` at `*bit_pos` (LSB-first), advancing the
/// cursor. ORs into `buf`, so the target bits must still be zero, and the
/// buffer must cover the final bit position.
pub(crate) fn set_bits(buf: &mut [u8], bit_pos: &mut i32, mut value: u32, mut total_bits: u32) {
    while total_bits != 0 {
        let bits_to_write = (total_bits as i32).min(8 - (*bit_pos & 7)) as u32;
        buf[(*bit_pos >> 3) as usize] |= (value << (*bit_pos & 7)) as u8;
        *bit_pos += bits_to_write as i32;
        total_bits -= bits_to_write;
        value >>= bits_to_write;
    }
}

/// BISE-encode five values from a trit range: each value splits into `n` low
/// bits plus a trit, the five trits pack into one 8-bit code, and that code's
/// bits interleave with the low bits in the trit-block layout the ASTC
/// specification defines.
pub(crate) fn encode_trits(buf: &mut [u8], values: &[u8; 5], bit_pos: &mut i32, n: i32) {
    for (value, width) in trit_fields(values, n) {
        set_bits(buf, bit_pos, value, width);
    }
}

/// The two bit fields, `(value, width)` in write order, that five values of
/// a trit range with `n` low bits each encode to.
#[inline]
fn trit_fields(values: &[u8; 5], n: i32) -> [(u32, u32); 2] {
    let mut trits = 0i32;
    let mut bits = [0u32; 5];
    let bit_mask = (1u32 << n) - 1;
    const MULS: [i32; 5] = [1, 3, 9, 27, 81];
    for i in 0..5 {
        let t = (values[i] as i32) >> n;
        trits += t * MULS[i];
        bits[i] = values[i] as u32 & bit_mask;
    }
    let tt = ASTC_TRIT_ENCODE[trits as usize] as u32;
    [
        (
            bits[0] | (extract_bits(tt, 0, 1) << n) | (bits[1] << (2 + n)),
            (n * 2 + 2) as u32,
        ),
        (
            extract_bits(tt, 2, 3)
                | (bits[2] << 2)
                | (extract_bits(tt, 4, 4) << (2 + n))
                | (bits[3] << (3 + n))
                | (extract_bits(tt, 5, 6) << (3 + n * 2))
                | (bits[4] << (5 + n * 2))
                | (extract_bits(tt, 7, 7) << (5 + n * 3)),
            (n * 3 + 6) as u32,
        ),
    ]
}

/// BISE-encode three values from a quint range: each value splits into `n`
/// low bits plus a quint, the three quints pack into one 7-bit code, and that
/// code's bits interleave with the low bits in the quint-block layout the ASTC
/// specification defines. The quint code table is caller-supplied because two
/// variants are in use that differ only at index 124 (three max quints), one
/// coding 31 and the other 7. Both decode identically, but byte-exact output
/// requires each pack path to use its own variant.
fn encode_quints_tab(w: &mut BlockWriter, values: &[u8; 5], n: i32, tab: &[u8; 125]) {
    let mut quints = 0i32;
    let mut bits = [0u32; 3];
    let bit_mask = (1u32 << n) - 1;
    const MULS: [i32; 3] = [1, 5, 25];
    for i in 0..3 {
        let t = (values[i] as i32) >> n;
        quints += t * MULS[i];
        bits[i] = values[i] as u32 & bit_mask;
    }
    let tt = tab[quints as usize] as u32;
    w.put(
        bits[0]
            | (extract_bits(tt, 0, 2) << n)
            | (bits[1] << (3 + n))
            | (extract_bits(tt, 3, 4) << (3 + n * 2))
            | (bits[2] << (5 + n * 2))
            | (extract_bits(tt, 5, 6) << (5 + n * 3)),
        (7 + n * 3) as u32,
    );
}

/// BISE-pack `num_vals` values of `src` into `dst` starting at `bit_pos`,
/// using the trit, quint, or plain-bits encoding that `range` selects, and
/// the quint code table `quint_tab` (see `encode_quints_tab` for why two
/// copies exist).
pub(crate) fn pack_bise_tab(
    dst: &mut [u8; 16],
    src: &[u8],
    bit_pos: i32,
    num_vals: i32,
    range: usize,
    quint_tab: &[u8; 125],
) {
    let mut w = BlockWriter::new(dst, bit_pos as u32);
    pack_bise_into(&mut w, src, num_vals, range, quint_tab);
    *dst = w.bytes();
}

/// BISE-pack `num_vals` values of `src` at the writer's cursor. A last
/// group's bits past the end of the block are dropped.
fn pack_bise_into(
    w: &mut BlockWriter,
    src: &[u8],
    num_vals: i32,
    range: usize,
    quint_tab: &[u8; 125],
) {
    let num_bits = ASTC_BISE_RANGE_TABLE[range][0];
    let group_size = if ASTC_BISE_RANGE_TABLE[range][1] != 0 {
        5
    } else if ASTC_BISE_RANGE_TABLE[range][2] != 0 {
        3
    } else {
        0
    };

    if group_size != 0 {
        let total_groups = if group_size == 5 {
            (num_vals + 4) / 5
        } else {
            (num_vals + 2) / 3
        };
        for g in 0..total_groups {
            let mut vals = [0u8; 5];
            let limit = group_size.min(num_vals - g * group_size);
            for i in 0..limit {
                vals[i as usize] = src[(g * group_size + i) as usize];
            }
            if group_size == 5 {
                for (value, width) in trit_fields(&vals, num_bits) {
                    w.put(value, width);
                }
            } else {
                encode_quints_tab(w, &vals, num_bits, quint_tab);
            }
        }
    } else {
        for &v in &src[..num_vals as usize] {
            w.put(v as u32, num_bits as u32);
        }
    }
}

/// Pack a solid color as an LDR void-extent block: a constant-color block
/// whose extent coordinates are all ones (meaning no extent), with each 8-bit
/// channel replicated into the 16 bits of its void-extent color field.
fn pack_astc_solid_block(color: crate::color::Color32) -> [u8; 16] {
    let [r, g, b, a] = color.c;
    // the void-extent header, then each channel replicated into the 16 bits
    // of its void-extent color field
    [
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, r, r, g, g, b, b, a, a,
    ]
}

/// ASTC stores weights with their bits reversed: a 2-bit weight value's
/// bit-reversed form, for the packers that write weights one at a time.
pub(crate) const REV2: [u8; 4] = [0, 2, 1, 3];

/// Pack a decoded ASTC block description into the 16-byte physical block.
fn pack_astc_block(block: &super::unpack::AstcBlockDesc, uastc_mode: u32) -> [u8; 16] {
    let total_weights = if block.dual_plane { 32 } else { 16 };

    let mut w = BlockWriter::default();
    w.put(
        MODE_ASTC_BLOCK_MODE[uastc_mode as usize],
        ASTC_BLOCK_MODE_BITS as u32,
    );
    let bits_per_weight = ASTC_BISE_RANGE_TABLE[block.weight_range as usize][0];

    w.put((block.subsets - 1) as u32, ASTC_PART_BITS);

    if block.subsets == 1 {
        w.put(block.cem as u32, ASTC_CEM_BITS);
    } else {
        w.put(block.partition_seed as u32, ASTC_PARTITION_INDEX_BITS);
        // low 2 bits zero: every subset shares the single CEM in the top 4 bits
        w.put(((block.cem << 2) & 63) as u32, ASTC_CEM_BITS + 2);
    }

    if block.dual_plane {
        // the CCS field sits directly below the weight data, which fills the
        // block downward from bit 127
        let total_weight_bits = total_weights * bits_per_weight;
        let ccs_bit_pos = (128 - total_weight_bits - ASTC_CCS_BITS as i32) as u32;
        w.put_at(block.ccs as u32, ASTC_CCS_BITS, ccs_bit_pos);
    }

    // the CEM's high bits give its class; a subset has class + 1 endpoint
    // pairs, two BISE values each
    let num_cem_pairs = (1 + (block.cem >> 2)) * block.subsets;
    pack_bise_into(
        &mut w,
        &block.endpoints,
        num_cem_pairs * 2,
        ENDPOINT_RANGES[uastc_mode as usize] as usize,
        &ASTC_QUINT_ENCODE,
    );

    // Weight bits, written in reverse bit order from the top of the block:
    // weight `i`'s bit `k` is block bit `127 - i * bits_per_weight - k`. So
    // the weights packed LSB-first in texel order, bit-reversed as a whole,
    // are the top of the block: one shift-and-OR pass over the texels (a
    // vector operation where the target has one) and one bit reversal.
    let b = bits_per_weight as u32;
    if (1..=5).contains(&b) {
        let mask = (1u64 << b) - 1;
        let weights = &block.weights[..total_weights as usize];
        if total_weights as u32 * b <= 64 {
            let mut packed = 0u64;
            for (i, &wt) in weights.iter().enumerate() {
                packed |= (u64::from(wt) & mask) << (i as u32 * b);
            }
            w.or_high(packed.reverse_bits());
        } else {
            let mut packed = 0u128;
            for (i, &wt) in weights.iter().enumerate() {
                packed |= u128::from(u64::from(wt) & mask) << (i as u32 * b);
            }
            let top = packed.reverse_bits();
            w.or_low(top as u64);
            w.or_high((top >> 64) as u64);
        }
    }

    w.bytes()
}

/// Decode a 16-byte UASTC block and repack it as a 16-byte ASTC 4x4 block.
/// `None` on an invalid source block. The unpack is run with the
/// blue-contraction check on (the `true` argument): subsets whose endpoints
/// would trigger ASTC blue contraction get their endpoints swapped and weights
/// inverted, so the repacked block decodes without it. ETC1 hints are not read
/// (the `false` argument) since they are not needed to repack ASTC.
pub fn transcode_uastc_to_astc(src: &[u8; 16]) -> Option<[u8; 16]> {
    let u = unpack_to_block(src, true, false)?;
    if u.mode == UASTC_MODE_INDEX_SOLID_COLOR {
        Some(pack_astc_solid_block(u.solid_color))
    } else {
        Some(pack_astc_block(&u.astc, u.mode))
    }
}
