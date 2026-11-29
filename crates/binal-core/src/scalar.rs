//! Scalar wire formats: integers, floats, varints, and text.
//!
//! Each format is a pair of functions, one per direction, kept side by
//! side so they cannot drift apart.

use num_bigint::{BigInt, Sign};
use num_traits::{One, Signed, Zero};

use crate::schema::{ByteOrder, Encoding, FloatFormat, VarIntKind};
use crate::value::Value;

/// A whole-byte integer from `bytes` in `order`.
pub(crate) fn int_from_bytes(bytes: &[u8], order: ByteOrder, signed: bool) -> Value {
    // The common widths, without assembling a 128-bit pattern.
    macro_rules! word {
        ($u:ty, $i:ty) => {{
            let b = bytes.try_into().expect("width checked");
            Value::Int(match (order, signed) {
                (ByteOrder::Big, false) => <$u>::from_be_bytes(b) as i128,
                (ByteOrder::Little, false) => <$u>::from_le_bytes(b) as i128,
                (ByteOrder::Big, true) => <$i>::from_be_bytes(b) as i128,
                (ByteOrder::Little, true) => <$i>::from_le_bytes(b) as i128,
            })
        }};
    }
    match bytes.len() {
        1 => {
            return Value::Int(if signed {
                bytes[0] as i8 as i128
            } else {
                bytes[0] as i128
            });
        }
        2 => return word!(u16, i16),
        4 => return word!(u32, i32),
        8 => return word!(u64, i64),
        _ => {}
    }
    let mut raw: u128 = 0;
    match order {
        ByteOrder::Big => {
            for &b in bytes {
                raw = (raw << 8) | b as u128;
            }
        }
        ByteOrder::Little => {
            for &b in bytes.iter().rev() {
                raw = (raw << 8) | b as u128;
            }
        }
    }
    int_from_raw(raw, bytes.len() as u32 * 8, signed)
}

/// An integer from its `bits`-wide two's complement or unsigned pattern.
pub(crate) fn int_from_raw(raw: u128, bits: u32, signed: bool) -> Value {
    if signed {
        let shift = 128 - bits;
        Value::Int(((raw << shift) as i128) >> shift)
    } else if raw > i128::MAX as u128 {
        Value::BigInt(std::sync::Arc::new(BigInt::from(raw)))
    } else {
        Value::Int(raw as i128)
    }
}

/// The `bits`-wide pattern of an integer value, if it fits.
pub(crate) fn int_to_raw(v: &Value, bits: u32, signed: bool) -> Option<u128> {
    let fits_signed =
        |x: i128| bits >= 128 || (-(1i128 << (bits - 1))..(1i128 << (bits - 1))).contains(&x);
    match v {
        Value::Int(x) if signed => fits_signed(*x).then(|| (*x as u128) & mask(bits)),
        Value::Int(x) => (*x >= 0 && (bits >= 127 || *x < (1i128 << bits))).then_some(*x as u128),
        Value::Enum(e) => int_to_raw(&Value::Int(e.value), bits, signed),
        Value::BigInt(b) if !signed && bits == 128 && b.sign() == Sign::Plus => {
            let (_, digits) = b.to_u64_digits();
            (digits.len() <= 2).then(|| {
                digits
                    .iter()
                    .rev()
                    .fold(0u128, |acc, &d| (acc << 64) | d as u128)
            })
        }
        _ => None,
    }
}

pub(crate) fn mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

pub(crate) fn int_to_bytes(raw: u128, nbytes: usize, order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::with_capacity(nbytes);
    push_int(&mut out, raw, nbytes, order);
    out
}

/// Append the low `nbytes` bytes of `raw` in `order`.
pub(crate) fn push_int(out: &mut Vec<u8>, raw: u128, nbytes: usize, order: ByteOrder) {
    match order {
        ByteOrder::Big => out.extend_from_slice(&raw.to_be_bytes()[16 - nbytes..]),
        ByteOrder::Little => out.extend_from_slice(&raw.to_le_bytes()[..nbytes]),
    }
}

pub(crate) fn float_from_bytes(bytes: &[u8], format: FloatFormat, order: ByteOrder) -> f64 {
    let raw = match int_from_bytes(bytes, order, false) {
        Value::Int(v) => v as u64,
        _ => unreachable!("floats are at most 64 bits"),
    };
    match format {
        FloatFormat::Binary16 => half::f16::from_bits(raw as u16).to_f64(),
        FloatFormat::Bfloat16 => half::bf16::from_bits(raw as u16).to_f64(),
        FloatFormat::Binary32 => f32::from_bits(raw as u32) as f64,
        FloatFormat::Binary64 => f64::from_bits(raw),
    }
}

/// The bytes of a float, or an error when a finite value is out of
/// the format's range (it would silently become infinity otherwise).
pub(crate) fn float_to_bytes(
    v: f64,
    format: FloatFormat,
    order: ByteOrder,
) -> Result<Vec<u8>, String> {
    let (raw, back) = match format {
        FloatFormat::Binary16 => {
            let h = half::f16::from_f64(v);
            (h.to_bits() as u128, h.to_f64())
        }
        FloatFormat::Bfloat16 => {
            let h = half::bf16::from_f64(v);
            (h.to_bits() as u128, h.to_f64())
        }
        FloatFormat::Binary32 => {
            let f = v as f32;
            (f.to_bits() as u128, f as f64)
        }
        FloatFormat::Binary64 => (v.to_bits() as u128, v),
    };
    if v.is_finite() && back.is_infinite() {
        return Err(format!(
            "{v} is out of range for {}-bit floats",
            format.bits()
        ));
    }
    Ok(int_to_bytes(raw, format.bits() as usize / 8, order))
}

/// Decode a varint from the start of `data`; returns the value and the
/// bytes it used, or `None` if `data` ends first.
pub(crate) fn varint_decode(
    data: &[u8],
    kind: VarIntKind,
    max_bytes: u32,
) -> Result<Option<(Value, usize)>, String> {
    if kind == VarIntKind::Sqlite {
        let mut raw: u64 = 0;
        for (i, &b) in data.iter().take(9).enumerate() {
            if i == 8 {
                raw = (raw << 8) | b as u64;
                return Ok(Some((Value::Int(raw as i64 as i128), 9)));
            }
            raw = (raw << 7) | (b & 0x7f) as u64;
            if b & 0x80 == 0 {
                return Ok(Some((Value::Int(raw as i64 as i128), i + 1)));
            }
        }
        return Ok(None);
    }
    let cap = match kind {
        VarIntKind::Zigzag { bits: Some(bits) } => (bits + 1).div_ceil(7),
        _ => max_bytes,
    };
    let mut groups = 0usize;
    let mut end = None;
    for (i, &b) in data.iter().enumerate() {
        if i as u32 >= cap {
            return Err(format!("the varint is longer than {cap} bytes"));
        }
        if b & 0x80 == 0 {
            end = Some(i + 1);
            break;
        }
        groups += 1;
    }
    let Some(len) = end else {
        if data.len() as u32 >= cap {
            return Err(format!("the varint is longer than {cap} bytes"));
        }
        return Ok(None);
    };
    debug_assert_eq!(groups + 1, len);
    let bytes = &data[..len];
    let mut value = BigInt::zero();
    match kind {
        VarIntKind::Vlq => {
            for &b in bytes {
                value = (value << 7) | BigInt::from(b & 0x7f);
            }
        }
        _ => {
            for &b in bytes.iter().rev() {
                value = (value << 7) | BigInt::from(b & 0x7f);
            }
        }
    }
    let total_bits = 7 * len;
    let value = match kind {
        VarIntKind::Sleb128 if bytes[len - 1] & 0x40 != 0 => value - (BigInt::one() << total_bits),
        VarIntKind::Zigzag { bits } => {
            let decoded: BigInt = if (&value & BigInt::one()).is_zero() {
                value >> 1u32
            } else {
                -((value >> 1u32) + BigInt::one())
            };
            if let Some(bits) = bits {
                let half = BigInt::one() << (bits - 1);
                if decoded < -half.clone() || decoded >= half {
                    return Err(format!(
                        "the zigzag value {decoded} does not fit {bits} bits"
                    ));
                }
            }
            decoded
        }
        _ => value,
    };
    Ok(Some((Value::from_bigint(value), len)))
}

pub(crate) fn varint_encode(v: &Value, kind: VarIntKind) -> Result<Vec<u8>, String> {
    let value = match v {
        Value::Int(i) => BigInt::from(*i),
        Value::BigInt(b) => (**b).clone(),
        Value::Enum(e) => BigInt::from(e.value),
        other => return Err(format!("a varint needs an integer, not {}", other.kind())),
    };
    if kind == VarIntKind::Sqlite {
        let raw: i64 = i64::try_from(&value)
            .map_err(|_| format!("{value} does not fit a 64-bit SQLite varint"))?;
        let raw = raw as u64;
        if raw >> 56 != 0 {
            let mut out = Vec::with_capacity(9);
            for i in (0..8).rev() {
                out.push((((raw >> 8) >> (7 * i)) & 0x7f) as u8 | 0x80);
            }
            out.push(raw as u8);
            return Ok(out);
        }
        let mut groups = vec![(raw & 0x7f) as u8];
        let mut rest = raw >> 7;
        while rest != 0 {
            groups.push((rest & 0x7f) as u8 | 0x80);
            rest >>= 7;
        }
        groups.reverse();
        return Ok(groups);
    }
    let unsigned = match kind {
        VarIntKind::Zigzag { bits } => {
            if let Some(bits) = bits {
                let half = BigInt::one() << (bits - 1);
                if value < -half.clone() || value >= half {
                    return Err(format!("{value} does not fit a {bits}-bit zigzag varint"));
                }
            }
            if value.is_negative() {
                ((-value) << 1) - 1
            } else {
                value << 1
            }
        }
        VarIntKind::Sleb128 => value,
        _ if value.is_negative() => {
            return Err(format!("{value} is negative; this varint is unsigned"));
        }
        _ => value,
    };
    let mut groups = Vec::new();
    let mut rest = unsigned;
    let seven = BigInt::from(0x7f);
    loop {
        let group = u8::try_from(&rest & &seven).unwrap();
        rest >>= 7;
        let done = if kind == VarIntKind::Sleb128 {
            (rest.is_zero() && group & 0x40 == 0) || (rest == BigInt::from(-1) && group & 0x40 != 0)
        } else {
            rest.is_zero()
        };
        groups.push(group);
        if done {
            break;
        }
    }
    if kind == VarIntKind::Vlq {
        groups.reverse();
    }
    let last = groups.len() - 1;
    for g in &mut groups[..last] {
        *g |= 0x80;
    }
    Ok(groups)
}

pub(crate) fn decode_text(raw: &[u8], encoding: Encoding) -> Result<String, String> {
    let units = |n: usize| -> Result<(), String> {
        if raw.len().is_multiple_of(n) {
            Ok(())
        } else {
            Err(format!(
                "{} bytes are not a whole number of {n}-byte {} code units",
                raw.len(),
                encoding.name()
            ))
        }
    };
    match encoding {
        Encoding::Utf8 => {
            String::from_utf8(raw.to_vec()).map_err(|e| format!("invalid UTF-8: {e}"))
        }
        Encoding::Ascii => match raw.iter().position(|b| !b.is_ascii()) {
            Some(i) => Err(format!("byte 0x{:02x} at {i} is not ASCII", raw[i])),
            None => Ok(raw.iter().map(|&b| b as char).collect()),
        },
        Encoding::Latin1 => Ok(raw.iter().map(|&b| b as char).collect()),
        Encoding::Utf16le | Encoding::Utf16be => {
            units(2)?;
            let words = raw.as_chunks::<2>().0.iter().map(|c| {
                if encoding == Encoding::Utf16le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                }
            });
            char::decode_utf16(words)
                .collect::<Result<String, _>>()
                .map_err(|e| format!("invalid UTF-16: {e}"))
        }
        Encoding::Utf32le | Encoding::Utf32be => {
            units(4)?;
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| {
                    let arr = [c[0], c[1], c[2], c[3]];
                    let code = if encoding == Encoding::Utf32le {
                        u32::from_le_bytes(arr)
                    } else {
                        u32::from_be_bytes(arr)
                    };
                    char::from_u32(code)
                        .ok_or_else(|| format!("invalid UTF-32 code point 0x{code:x}"))
                })
                .collect()
        }
    }
}

pub(crate) fn encode_text(text: &str, encoding: Encoding) -> Result<Vec<u8>, String> {
    Ok(match encoding {
        Encoding::Utf8 => text.as_bytes().to_vec(),
        Encoding::Ascii => {
            if let Some(c) = text.chars().find(|c| !c.is_ascii()) {
                return Err(format!("{c:?} is not ASCII"));
            }
            text.as_bytes().to_vec()
        }
        Encoding::Latin1 => text
            .chars()
            .map(|c| u8::try_from(c as u32).map_err(|_| format!("{c:?} is not in Latin-1")))
            .collect::<Result<_, _>>()?,
        Encoding::Utf16le => text.encode_utf16().flat_map(u16::to_le_bytes).collect(),
        Encoding::Utf16be => text.encode_utf16().flat_map(u16::to_be_bytes).collect(),
        Encoding::Utf32le => text
            .chars()
            .flat_map(|c| (c as u32).to_le_bytes())
            .collect(),
        Encoding::Utf32be => text
            .chars()
            .flat_map(|c| (c as u32).to_be_bytes())
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(v: i128, kind: VarIntKind) {
        let bytes = varint_encode(&Value::Int(v), kind).unwrap();
        let (back, len) = varint_decode(&bytes, kind, 1024).unwrap().unwrap();
        assert_eq!(
            (back, len),
            (Value::Int(v), bytes.len()),
            "{v} {kind:?} {bytes:x?}"
        );
    }

    #[test]
    fn varints() {
        assert_eq!(
            varint_encode(&Value::Int(300), VarIntKind::Uleb128).unwrap(),
            [0xac, 0x02]
        );
        assert_eq!(
            varint_encode(&Value::Int(-123456), VarIntKind::Sleb128).unwrap(),
            [0xc0, 0xbb, 0x78]
        );
        assert_eq!(
            varint_encode(&Value::Int(0x2000), VarIntKind::Vlq).unwrap(),
            [0xc0, 0x00]
        );
        assert_eq!(
            varint_encode(&Value::Int(-1), VarIntKind::Zigzag { bits: None }).unwrap(),
            [0x01]
        );
        for v in [
            0,
            1,
            127,
            128,
            240,
            2287,
            67823,
            1 << 40,
            (1 << 56) - 1,
            1 << 56,
            i64::MAX as i128,
            -1,
            i64::MIN as i128,
        ] {
            round_trip(v, VarIntKind::Sqlite);
        }
        for v in [0, 1, -1, 63, -64, 64, -65, i64::MIN as i128, i128::MAX] {
            round_trip(v, VarIntKind::Sleb128);
            round_trip(v, VarIntKind::Zigzag { bits: None });
        }
        assert!(
            varint_decode(&[0x80, 0x80], VarIntKind::Uleb128, 1024)
                .unwrap()
                .is_none()
        );
        assert!(varint_decode(&[0xff; 6], VarIntKind::Zigzag { bits: Some(32) }, 1024).is_err());
    }

    #[test]
    fn sqlite_varint_reference_values() {
        // From the SQLite file format documentation.
        assert_eq!(
            varint_encode(&Value::Int(240), VarIntKind::Sqlite).unwrap(),
            [0x81, 0x70]
        );
        let nine = varint_encode(&Value::Int(-1), VarIntKind::Sqlite).unwrap();
        assert_eq!(nine, [0xff; 9]);
    }

    #[test]
    fn signed_int_patterns() {
        assert_eq!(int_from_raw(0b111, 3, true), Value::Int(-1));
        assert_eq!(int_to_raw(&Value::Int(-1), 3, true), Some(0b111));
        assert_eq!(int_to_raw(&Value::Int(4), 3, true), None);
        assert_eq!(int_to_raw(&Value::Int(8), 3, false), None);
        let max = int_from_raw(u128::MAX, 128, false);
        assert_eq!(int_to_raw(&max, 128, false), Some(u128::MAX));
    }
}
