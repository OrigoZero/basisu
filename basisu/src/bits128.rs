//! Bit fields of a 16-byte block: LSB-first reads and writes in the byte
//! order UASTC, BC7 and ASTC blocks are stored in. A block is held as its two
//! 64-bit halves and every field is a shift and a mask of them, so a field
//! never walks the block byte by byte.

/// The 16 bytes of a block as one little-endian integer.
#[inline]
pub fn load(bytes: &[u8; 16]) -> u128 {
    u128::from_le_bytes(*bytes)
}

/// The low `n` bits set, for `n` in `0..=64`.
#[inline(always)]
pub fn mask64(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

/// A cursor reading LSB-first fields out of a block, held as its low and
/// high 64 bits so a field is a few 64-bit shifts of values already in
/// registers.
#[derive(Clone, Copy)]
pub struct BlockReader {
    lo: u64,
    hi: u64,
    /// The bit the next read starts at.
    pub ofs: u32,
}

impl BlockReader {
    /// A reader at bit `ofs` of `bytes`.
    #[inline]
    pub fn new(bytes: &[u8; 16], ofs: u32) -> Self {
        let v = load(bytes);
        Self {
            lo: v as u64,
            hi: (v >> 64) as u64,
            ofs,
        }
    }

    /// The next `n` bits (`n` in `0..=32`), advancing the cursor by `n`.
    /// Bits past the end of the block read as zero.
    #[inline(always)]
    pub fn read(&mut self, n: u32) -> u32 {
        let r = (self.peek64() & mask64(n)) as u32;
        self.ofs += n;
        r
    }

    /// The 64 bits from the cursor on, without advancing it. Bits past the
    /// end of the block read as zero.
    #[inline(always)]
    pub fn peek64(&self) -> u64 {
        let ofs = self.ofs;
        if ofs < 64 {
            // two shifts so that `ofs == 0` shifts the high half by 64 in
            // total, which leaves nothing of it
            (self.lo >> ofs) | ((self.hi << 1) << (63 - ofs))
        } else if ofs < 128 {
            self.hi >> (ofs - 64)
        } else {
            0
        }
    }
}

/// A block being written LSB-first, held as its low and high 64 bits. A
/// field is shifted into whichever half (or both) it lands in with 64-bit
/// shifts, which every target runs in one instruction; a `u128` shift by a
/// variable amount is several, and the slowest step of a block's encode.
#[derive(Clone, Copy, Default)]
pub struct BlockWriter {
    lo: u64,
    hi: u64,
    /// The bit the next write starts at.
    pub ofs: u32,
}

impl BlockWriter {
    /// A writer holding `bytes`, at bit `ofs`.
    #[inline]
    pub fn new(bytes: &[u8; 16], ofs: u32) -> Self {
        let v = load(bytes);
        Self {
            lo: v as u64,
            hi: (v >> 64) as u64,
            ofs,
        }
    }

    /// OR `n` bits of `val` in at the cursor and advance it by `n`, as
    /// [`BlockWriter::put_at`] writes them.
    #[inline(always)]
    pub fn put(&mut self, val: u32, n: u32) {
        self.put_at(val, n, self.ofs);
        self.ofs += n;
    }

    /// OR `val`, a field of `n` bits (`n` at most 64, `val` no wider than
    /// `n`), in at the cursor and advance it by `n`.
    #[inline(always)]
    pub fn put64(&mut self, val: u64, n: u32) {
        let ofs = self.ofs;
        if ofs < 64 {
            self.lo |= val << ofs;
            // the bits that cross into the high half; two shifts so that
            // `ofs == 0` shifts by 64 in total, which leaves nothing
            self.hi |= (val >> 1) >> (63 - ofs);
        } else if ofs < 128 {
            self.hi |= val << (ofs - 64);
        }
        self.ofs += n;
    }

    /// OR `n` bits of `val` in at bit `ofs`, leaving the cursor where it is.
    /// This is the byte-wise writer `bc7::set_block_bits` and
    /// `astc_pack::set_bits` implement, bit for bit: that writer ORs whole
    /// shifted bytes, so a `val` wider than `n` bits also fills the rest of
    /// the last byte the field reaches with its next bits, and so does this.
    /// Bits past the end of the block are dropped.
    #[inline(always)]
    pub fn put_at(&mut self, val: u32, n: u32, ofs: u32) {
        if n == 0 || ofs >= 128 {
            return;
        }
        let end = ofs + n;
        let pad = (8 - (end & 7)) & 7;
        // at most 39 bits: 32 of `val` and 7 of padding
        let field = u64::from(val) & mask64(n + pad);
        if ofs < 64 {
            self.lo |= field << ofs;
            // the bits that cross into the high half; two shifts so that
            // `ofs == 0` shifts by 64 in total, which leaves nothing
            self.hi |= (field >> 1) >> (63 - ofs);
        } else {
            self.hi |= field << (ofs - 64);
        }
    }

    /// OR `bits` into the block's low 64 bits.
    #[inline(always)]
    pub fn or_low(&mut self, bits: u64) {
        self.lo |= bits;
    }

    /// OR `bits` into the block's high 64 bits.
    #[inline(always)]
    pub fn or_high(&mut self, bits: u64) {
        self.hi |= bits;
    }

    /// The block's 16 bytes.
    #[inline]
    pub fn bytes(&self) -> [u8; 16] {
        (u128::from(self.hi) << 64 | u128::from(self.lo)).to_le_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte-wise writer `BlockWriter::put` reproduces.
    fn put_bytewise(bytes: &mut [u8; 16], mut val: u32, mut num_bits: u32, ofs: &mut u32) {
        while num_bits != 0 {
            let n = (8 - (*ofs & 7)).min(num_bits);
            bytes[(*ofs >> 3) as usize] |= (val << (*ofs & 7)) as u8;
            val >>= n;
            num_bits -= n;
            *ofs += n;
        }
    }

    /// The byte-wise reader `BlockReader::read` reproduces.
    fn read_bytewise(buf: &[u8; 16], bit_offset: &mut u32, codesize: u32) -> u32 {
        let mut bits = 0u64;
        let mut total = 0u32;
        while total < codesize {
            let bbo = *bit_offset & 7;
            let n = (codesize - total).min(8 - bbo);
            let b = (buf[(*bit_offset >> 3) as usize] >> bbo) as u32 & ((1u32 << n) - 1);
            bits |= (b as u64) << total;
            total += n;
            *bit_offset += n;
        }
        bits as u32
    }

    /// A small deterministic generator for the cases below.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn put_matches_the_bytewise_writer_for_every_offset_width_and_wide_value() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for ofs in 0..128u32 {
            for n in 1..=24u32.min(128 - ofs) {
                for _ in 0..8 {
                    let val = next(&mut state) as u32;
                    let base: [u8; 16] = (next(&mut state) as u128 * 0x1_0000_0001).to_le_bytes();
                    // a value that fits, and the same value with its high bits left in
                    for v in [val & ((1u32 << n.min(31)) - 1), val] {
                        let mut want = base;
                        let mut o = ofs;
                        put_bytewise(&mut want, v, n, &mut o);
                        let mut w = BlockWriter::new(&base, ofs);
                        w.put(v, n);
                        assert_eq!(w.bytes(), want, "ofs {ofs} n {n} val {v:#x}");
                        assert_eq!(w.ofs, o);
                    }
                }
            }
        }
    }

    #[test]
    fn read_matches_the_bytewise_reader_for_every_offset_and_width() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..64 {
            let bytes: [u8; 16] =
                ((next(&mut state) as u128) << 64 | next(&mut state) as u128).to_le_bytes();
            for ofs in 0..128u32 {
                for n in 0..=32u32.min(128 - ofs) {
                    let mut o = ofs;
                    let want = read_bytewise(&bytes, &mut o, n);
                    let mut r = BlockReader::new(&bytes, ofs);
                    assert_eq!(r.read(n), want, "ofs {ofs} n {n}");
                    assert_eq!(r.ofs, o);
                }
            }
        }
    }
}
