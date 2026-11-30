//! Bit-level reading and writing over one address space.
//!
//! Positions are absolute bit offsets. A byte-aligned read or write
//! first moves to the next byte boundary, so bit fields followed by a
//! whole-byte field leave the rest of the partial byte unused.
//!
//! Bit order decides which bit of a byte comes first: `msb` takes the
//! most significant bit first and accumulates values most significant
//! bit first; `lsb` takes the least significant bit first and
//! accumulates values least significant bit first.

use crate::error::{Error, ErrorKind, Phase};
use crate::schema::BitOrder;

/// A cursor over the input: a position and the end of the region it
/// may read. Cheap to copy; a positioned read copies the cursor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reader {
    /// Bit position.
    pub pos: u64,
    /// Region end, in bytes.
    pub end: u64,
    pub bit_order: BitOrder,
    /// The first bit read since this was last reset: where the value
    /// being read actually starts, after any alignment it performed.
    pub first: Option<u64>,
    /// Whether `end` is a frame's end rather than the end of the input.
    /// Reading past a frame is malformed data; reading past the input
    /// means more input may be needed.
    pub framed: bool,
}

impl Reader {
    pub fn new(end: u64) -> Self {
        Reader {
            pos: 0,
            end,
            bit_order: BitOrder::Msb,
            first: None,
            framed: false,
        }
    }

    /// A cursor at byte `at` of an address space of `end` bytes.
    pub fn at(at: u64, end: u64, bit_order: BitOrder) -> Self {
        Reader {
            pos: at * 8,
            end,
            bit_order,
            first: None,
            framed: false,
        }
    }

    /// A cursor over the frame `[self, self + size)`.
    pub fn frame(&self, size_bytes: u64) -> Self {
        Reader {
            end: self.byte_pos() + size_bytes,
            first: None,
            framed: true,
            ..*self
        }
    }

    /// The current byte position, rounded up past a partial byte.
    pub fn byte_pos(&self) -> u64 {
        self.pos.div_ceil(8)
    }

    pub fn align(&mut self) {
        self.pos = self.pos.div_ceil(8) * 8;
    }

    pub fn set_bit_order(&mut self, order: BitOrder) {
        if order != self.bit_order {
            self.align();
            self.bit_order = order;
        }
    }

    /// Bytes left in the region from the (aligned) position.
    pub fn remaining(&self) -> u64 {
        self.end.saturating_sub(self.byte_pos())
    }

    pub fn short(&self, needed: u64) -> Error {
        let available = self.remaining();
        let kind = if !self.framed {
            ErrorKind::UnexpectedEnd { needed, available }
        } else {
            ErrorKind::Invalid(format!(
                "{needed} bytes are needed but the enclosing region has {available} left"
            ))
        };
        Error::new(Phase::Decode, kind).at(self.byte_pos())
    }

    /// Take `n` whole bytes; returns their byte range.
    pub fn take(&mut self, n: u64) -> Result<std::ops::Range<usize>, Error> {
        self.align();
        let start = self.pos / 8;
        if n > self.end.saturating_sub(start) {
            return Err(self.short(n));
        }
        if n > 0 {
            self.first.get_or_insert(self.pos);
        }
        self.pos += n * 8;
        Ok(start as usize..(start + n) as usize)
    }

    pub fn read_bits(&mut self, data: &[u8], width: u32) -> Result<u128, Error> {
        debug_assert!(width <= 128);
        if self.pos + width as u64 > self.end * 8 {
            let needed = (self.pos + width as u64).div_ceil(8) - self.pos / 8;
            let mut e = self.short(needed);
            e.offset = Some(self.pos / 8);
            return Err(e);
        }
        self.first.get_or_insert(self.pos);
        let mut result: u128 = 0;
        let mut done = 0u32;
        while done < width {
            let byte = data[(self.pos / 8) as usize];
            let bit = (self.pos % 8) as u32;
            let take = (8 - bit).min(width - done);
            let mask = ((1u16 << take) - 1) as u8;
            match self.bit_order {
                BitOrder::Msb => {
                    let chunk = (byte >> (8 - bit - take)) & mask;
                    result = (result << take) | chunk as u128;
                }
                BitOrder::Lsb => {
                    let chunk = (byte >> bit) & mask;
                    result |= (chunk as u128) << done;
                }
            }
            self.pos += take as u64;
            done += take;
        }
        Ok(result)
    }
}

/// An output buffer written at arbitrary bit positions.
///
/// Every written bit is recorded, so two writes to the same bits must
/// agree: a conflicting overlap is an error, never a silent overwrite.
/// Unwritten gaps are zero.
pub(crate) struct Writer {
    pub buf: Vec<u8>,
    /// Which bits of each byte of `buf` have been written.
    claimed: Vec<u8>,
    pub pos: u64,
    pub bit_order: BitOrder,
    /// The first bit written since this was last reset (see [`Reader::first`]).
    pub first: Option<u64>,
    max_size: u64,
    /// How many bytes were there to begin with.
    base: usize,
    /// Over original bytes, for each of them: how often it was reserved
    /// (from 2 up, in steps of 2), and whether it was written again (1).
    marks: Vec<u8>,
    /// While a trial write is in progress: the original contents of each
    /// byte changed, so the trial can be undone.
    journal: Option<Journal>,
}

struct Journal {
    len: usize,
    pos: u64,
    bit_order: BitOrder,
    first: Option<u64>,
    changed: Vec<(usize, u8, u8, u8)>,
}

impl Writer {
    pub fn new(max_size: u64) -> Self {
        Writer {
            buf: Vec::new(),
            claimed: Vec::new(),
            pos: 0,
            bit_order: BitOrder::Msb,
            first: None,
            max_size,
            base: 0,
            marks: Vec::new(),
            journal: None,
        }
    }

    pub fn byte_pos(&self) -> u64 {
        self.pos.div_ceil(8)
    }

    pub fn align(&mut self) {
        self.pos = self.pos.div_ceil(8) * 8;
    }

    pub fn set_bit_order(&mut self, order: BitOrder) {
        if order != self.bit_order {
            self.align();
            self.bit_order = order;
        }
    }

    /// Start a trial: writes until [`Writer::rollback`] can be undone.
    pub fn begin_trial(&mut self) {
        debug_assert!(self.journal.is_none(), "trials do not nest");
        self.journal = Some(Journal {
            len: self.buf.len(),
            pos: self.pos,
            bit_order: self.bit_order,
            first: self.first,
            changed: Vec::new(),
        });
    }

    /// Keep the trial's writes.
    pub fn commit_trial(&mut self) {
        self.journal = None;
    }

    /// Undo every write since [`Writer::begin_trial`].
    pub fn rollback_trial(&mut self) {
        let j = self.journal.take().expect("a trial is in progress");
        for &(i, byte, claimed, mark) in j.changed.iter().rev() {
            if i < j.len {
                self.buf[i] = byte;
                self.claimed[i] = claimed;
                if let Some(m) = self.marks.get_mut(i) {
                    *m = mark;
                }
            }
        }
        self.buf.truncate(j.len);
        self.claimed.truncate(j.len);
        self.pos = j.pos;
        self.bit_order = j.bit_order;
        self.first = j.first;
    }

    fn record(&mut self, i: usize) {
        if let Some(j) = &mut self.journal
            && i < j.len
        {
            let mark = self.marks.get(i).copied().unwrap_or(0);
            j.changed.push((i, self.buf[i], self.claimed[i], mark));
        }
    }

    fn grow(&mut self, end_byte: u64) -> Result<(), Error> {
        if end_byte > self.max_size {
            return Err(Error::new(
                Phase::Encode,
                ErrorKind::Limit {
                    limit: "max_input_size",
                    max: self.max_size,
                    actual: end_byte,
                },
            ));
        }
        if end_byte as usize > self.buf.len() {
            self.buf.resize(end_byte as usize, 0);
            self.claimed.resize(end_byte as usize, 0);
        }
        Ok(())
    }

    fn conflict(at: u64) -> Error {
        Error::new(
            Phase::Encode,
            ErrorKind::Invalid(
                "two values are placed at overlapping bytes with different contents".into(),
            ),
        )
        .at(at)
    }

    /// Write whole bytes at the (aligned) position.
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<(), Error> {
        self.align();
        let start = self.pos / 8;
        self.grow(start + data.len() as u64)?;
        if !data.is_empty() {
            self.first.get_or_insert(self.pos);
        }
        let s = start as usize;
        if self.journal.is_some() {
            for i in s..s + data.len() {
                self.record(i);
            }
        }
        let dst = &mut self.buf[s..s + data.len()];
        let claimed = &mut self.claimed[s..s + data.len()];
        for (i, ((d, c), &b)) in dst.iter_mut().zip(claimed.iter_mut()).zip(data).enumerate() {
            if *c != 0 && (*d ^ b) & *c != 0 {
                return Err(Self::conflict(start + i as u64));
            }
            if *c != 0
                && let Some(m) = self.marks.get_mut(s + i)
            {
                *m |= 1;
            }
            *d = b;
            *c = 0xff;
        }
        self.pos += data.len() as u64 * 8;
        Ok(())
    }

    pub fn write_bits(&mut self, value: u128, width: u32) -> Result<(), Error> {
        let end = (self.pos + width as u64).div_ceil(8);
        self.grow(end)?;
        if width > 0 {
            self.first.get_or_insert(self.pos);
        }
        let mut done = 0u32;
        while done < width {
            let index = (self.pos / 8) as usize;
            let bit = (self.pos % 8) as u32;
            let take = (8 - bit).min(width - done);
            let chunk_mask = ((1u16 << take) - 1) as u8;
            let (chunk, shift) = match self.bit_order {
                BitOrder::Msb => (
                    ((value >> (width - done - take)) as u8) & chunk_mask,
                    8 - bit - take,
                ),
                BitOrder::Lsb => (((value >> done) as u8) & chunk_mask, bit),
            };
            let mask = chunk_mask << shift;
            let bits = chunk << shift;
            self.record(index);
            let (d, c) = (&mut self.buf[index], &mut self.claimed[index]);
            if *c & mask != 0 && (*d ^ bits) & *c & mask != 0 {
                return Err(Self::conflict(index as u64));
            }
            if *c & mask != 0
                && let Some(m) = self.marks.get_mut(index)
            {
                *m |= 1;
            }
            *d = (*d & !mask) | bits;
            *c |= mask;
            self.pos += take as u64;
            done += take;
        }
        Ok(())
    }

    /// A writer over existing bytes: gaps keep their original contents.
    pub fn over(original: Vec<u8>, max_size: u64) -> Self {
        let claimed = vec![0; original.len()];
        let base = original.len();
        Writer {
            buf: original,
            claimed,
            marks: vec![0; base],
            base,
            ..Writer::new(max_size)
        }
    }

    /// Write `width` bits to be decided later: the original ones, where
    /// there are any, as other values may share them.
    pub fn reserve(&mut self, width: u64) -> Result<(), Error> {
        let end = self.pos + width;
        while self.pos < end {
            let bit = (self.pos % 8) as u32;
            let take = ((8 - bit) as u64).min(end - self.pos) as u32;
            let byte = match self.buf.get((self.pos / 8) as usize) {
                Some(b) if self.pos / 8 < self.base as u64 => *b,
                _ => 0,
            };
            let shift = match self.bit_order {
                BitOrder::Msb => 8 - bit - take,
                BitOrder::Lsb => bit,
            };
            let mask = ((1u16 << take) - 1) as u8;
            let index = (self.pos / 8) as usize;
            self.write_bits(((byte >> shift) & mask) as u128, take)?;
            if let Some(m) = self.marks.get_mut(index) {
                *m = m.saturating_add(2);
            }
        }
        Ok(())
    }

    /// Whether the reserved byte `i` also holds a value that is final.
    /// Two reservations are not: they are filled in to agree.
    pub fn is_shared(&self, i: usize) -> bool {
        self.marks.get(i).is_some_and(|m| m & 1 != 0 && *m < 4)
    }

    /// Drop the bytes after the last one written.
    pub fn trim(&mut self) {
        let end = self
            .claimed
            .iter()
            .rposition(|c| *c != 0)
            .map_or(0, |i| i + 1);
        self.buf.truncate(end);
        self.claimed.truncate(end);
    }

    /// The written bytes; gaps nothing was written to are zero (or, for
    /// a writer made with [`Writer::over`], the original bytes).
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_round_trip_in_both_orders() {
        for order in [BitOrder::Msb, BitOrder::Lsb] {
            let mut w = Writer::new(1 << 20);
            w.bit_order = order;
            w.write_bits(0b101, 3).unwrap();
            w.write_bits(0x1ff, 9).unwrap();
            w.write_bits(1, 1).unwrap();
            let data = w.into_bytes();
            assert_eq!(data.len(), 2);
            let mut r = Reader::new(data.len() as u64);
            r.bit_order = order;
            assert_eq!(r.read_bits(&data, 3).unwrap(), 0b101);
            assert_eq!(r.read_bits(&data, 9).unwrap(), 0x1ff);
            assert_eq!(r.read_bits(&data, 1).unwrap(), 1);
        }
    }

    #[test]
    fn msb_layout_matches_reference() {
        // 3 bits 101 then 5 bits 00011 -> 1010_0011
        let mut w = Writer::new(16);
        w.write_bits(0b101, 3).unwrap();
        w.write_bits(0b00011, 5).unwrap();
        assert_eq!(w.into_bytes(), [0b1010_0011]);
        // lsb: first value in the low bits.
        let mut w = Writer::new(16);
        w.bit_order = BitOrder::Lsb;
        w.write_bits(0b101, 3).unwrap();
        w.write_bits(0b00011, 5).unwrap();
        assert_eq!(w.into_bytes(), [0b0001_1101]);
    }

    #[test]
    fn overlapping_writes_must_agree() {
        let mut w = Writer::new(16);
        w.write_bytes(&[1, 2]).unwrap();
        w.pos = 8;
        w.write_bytes(&[2]).unwrap();
        w.pos = 8;
        assert!(w.write_bytes(&[3]).is_err());
    }
}
