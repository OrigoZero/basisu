//! The block-at-a-time transcoder against the 0.1.0 reference, byte for byte,
//! over random blocks (which reach every mode, every field width and every
//! out-of-range value a block can hold) and over blocks of each mode.

use super::{astc_pack as ref_astc, bc7 as ref_bc7, unpack as ref_unpack};
use crate::uastc::{astc_pack, bc7, unpack};

/// A small deterministic generator for the blocks below.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn random_block(state: &mut u64) -> [u8; 16] {
    ((next(state) as u128) << 64 | next(state) as u128).to_le_bytes()
}

/// Random blocks, then for each of the 128 values the mode field's 7 bits
/// can hold, random blocks starting with it, so each mode is reached often.
fn blocks() -> impl Iterator<Item = [u8; 16]> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    (0..200_000usize).map(move |i| {
        let mut b = random_block(&mut state);
        if i >= 100_000 {
            b[0] = (b[0] & 0x80) | (i % 128) as u8;
        }
        b
    })
}

fn same_block(a: &unpack::UnpackedUastcBlock, b: &ref_unpack::UnpackedUastcBlock) -> bool {
    let (x, y) = (&a.astc, &b.astc);
    x.weight_range == y.weight_range
        && x.subsets == y.subsets
        && x.partition_seed == y.partition_seed
        && x.cem == y.cem
        && x.ccs == y.ccs
        && x.dual_plane == y.dual_plane
        && x.endpoints == y.endpoints
        && x.weights == y.weights
        && a.mode == b.mode
        && a.common_pattern == b.common_pattern
        && a.solid_color.c == b.solid_color.c
        && a.bc1_hint0 == b.bc1_hint0
        && a.bc1_hint1 == b.bc1_hint1
        && a.etc1_flip == b.etc1_flip
        && a.etc1_diff == b.etc1_diff
        && a.etc1_inten0 == b.etc1_inten0
        && a.etc1_inten1 == b.etc1_inten1
        && a.etc1_bias == b.etc1_bias
        && a.etc2_hints == b.etc2_hints
        && a.etc1_selector == b.etc1_selector
        && a.etc1_r == b.etc1_r
        && a.etc1_g == b.etc1_g
        && a.etc1_b == b.etc1_b
}

#[test]
fn optimal_endpoint_tables_match_the_exhaustive_search() {
    let ours: Vec<_> = bc7::build_mode6_optimal()
        .iter()
        .flatten()
        .map(|e| (e.m_error, e.m_lo, e.m_hi))
        .collect();
    let reference: Vec<_> = ref_bc7::build_mode6_optimal()
        .iter()
        .flatten()
        .map(|e| (e.m_error, e.m_lo, e.m_hi))
        .collect();
    assert_eq!(ours, reference);
    let ours: Vec<_> = bc7::build_mode5_optimal()
        .iter()
        .map(|e| (e.m_error, e.m_lo, e.m_hi))
        .collect();
    let reference: Vec<_> = ref_bc7::build_mode5_optimal()
        .iter()
        .map(|e| (e.m_error, e.m_lo, e.m_hi))
        .collect();
    assert_eq!(ours, reference);
}

#[test]
fn unpack_to_block_matches_the_reference() {
    let mut decoded = 0usize;
    for block in blocks() {
        for blue in [false, true] {
            for hints in [false, true] {
                let ours = unpack::unpack_to_block(&block, blue, hints);
                let reference = ref_unpack::unpack_to_block(&block, blue, hints);
                match (&ours, &reference) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert!(
                            same_block(a, b),
                            "block {block:02x?} blue {blue} hints {hints}"
                        );
                        decoded += 1;
                    }
                    _ => panic!("block {block:02x?}: one side refused it"),
                }
            }
        }
    }
    assert!(decoded > 500_000, "{decoded} blocks decoded");
}

#[test]
fn unpack_pixels_matches_the_reference() {
    for block in blocks() {
        let (Some(a), Some(b)) = (
            unpack::unpack_to_block(&block, false, false),
            ref_unpack::unpack_to_block(&block, false, false),
        ) else {
            continue;
        };
        for srgb in [false, true] {
            let ours =
                unpack::unpack_pixels(a.mode, a.common_pattern, a.solid_color, &a.astc, srgb);
            let reference =
                ref_unpack::unpack_pixels(b.mode, b.common_pattern, b.solid_color, &b.astc, srgb);
            assert_eq!(
                ours.map(|c| c.c),
                reference.map(|c| c.c),
                "block {block:02x?} srgb {srgb}"
            );
        }
    }
}

#[test]
fn bc7_transcode_matches_the_reference() {
    let mut transcoded = 0usize;
    for block in blocks() {
        let ours = bc7::transcode_uastc_to_bc7(&block);
        assert_eq!(
            ours,
            ref_bc7::transcode_uastc_to_bc7(&block),
            "block {block:02x?}"
        );
        transcoded += usize::from(ours.is_some());
    }
    assert!(transcoded > 100_000, "{transcoded} blocks transcoded");
}

#[test]
fn astc_transcode_matches_the_reference() {
    for block in blocks() {
        assert_eq!(
            astc_pack::transcode_uastc_to_astc(&block),
            ref_astc::transcode_uastc_to_astc(&block),
            "block {block:02x?}"
        );
    }
}
