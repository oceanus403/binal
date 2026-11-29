//! Properties that must hold for every input, not only for examples:
//! values round-trip through encode and decode for every scalar width
//! and byte order, and no input -- however corrupt -- makes a decoder
//! panic or allocate past its limits.

use std::path::PathBuf;

use binal_core::{Program, StructValue, Value};
use proptest::prelude::*;

fn program(src: &str) -> Program {
    Program::from_source(src).unwrap_or_else(|e| panic!("{}", e.render(src)))
}

/// A one-field struct `S { v: <ty> }` holding `v`.
fn one(v: Value) -> Value {
    Value::Struct(StructValue::new().with("v", v))
}

/// An integer type and a value in its range.
fn int_case() -> impl Strategy<Value = (String, i128)> {
    (1u32..=128, any::<bool>(), 0usize..3, any::<u128>()).prop_map(|(bits, signed, order, raw)| {
        // A byte-order suffix only applies to whole-byte, multi-byte ints.
        let suffix = if bits % 8 == 0 && bits > 8 {
            ["", "le", "be"][order]
        } else {
            ""
        };
        let ty = format!("{}{bits}{suffix}", if signed { 'i' } else { 'u' });
        let value = if signed {
            let shift = 128 - bits;
            ((raw << shift) as i128) >> shift
        } else if bits == 128 {
            (raw >> 1) as i128 // the unsigned 128-bit values that fit i128
        } else {
            (raw & ((1u128 << bits) - 1)) as i128
        };
        (ty, value)
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn integers_round_trip((ty, value) in int_case()) {
        // Bit fields are padded to a byte by the struct around them.
        let p = program(&format!("struct S {{ byte_order little, v: {ty} }}"));
        let entry = p.entry("S").unwrap();
        let bytes = entry.encode(&one(Value::Int(value))).unwrap();
        let bits: u32 = ty.trim_start_matches(['u', 'i']).trim_end_matches(['l', 'b', 'e']).parse().unwrap();
        prop_assert_eq!(bytes.len() as u32, bits.div_ceil(8));
        prop_assert_eq!(entry.decode(bytes).unwrap(), one(Value::Int(value)));
    }

    #[test]
    fn values_outside_an_integer_type_are_refused((ty, _) in int_case(), extra in 1i128..1000) {
        let p = program(&format!("struct S {{ byte_order little, v: {ty} }}"));
        let bits: u32 = ty.trim_start_matches(['u', 'i']).trim_end_matches(['l', 'b', 'e']).parse().unwrap();
        prop_assume!(bits < 120);
        let max = if ty.starts_with('i') { (1i128 << (bits - 1)) - 1 } else { (1i128 << bits) - 1 };
        prop_assert!(p.entry("S").unwrap().encode(&one(Value::Int(max + extra))).is_err());
    }

    #[test]
    fn varints_round_trip(kind in 0usize..6, raw in any::<i64>()) {
        let (ty, value) = match kind {
            0 => ("uleb128", raw.unsigned_abs() as i128),
            1 => ("sleb128", raw as i128),
            2 => ("vlq", raw.unsigned_abs() as i128),
            3 => ("zigzag", raw as i128),
            4 => ("zigzag64", raw as i128),
            _ => ("sqlite_varint", raw as i128),
        };
        let p = program(&format!("struct S {{ v: {ty} }}"));
        let entry = p.entry("S").unwrap();
        let bytes = entry.encode(&one(Value::Int(value))).unwrap();
        prop_assert_eq!(entry.decode(bytes).unwrap(), one(Value::Int(value)));
    }

    #[test]
    fn floats_round_trip_bit_exactly(bits in any::<u64>(), big in any::<bool>()) {
        let order = if big { "big" } else { "little" };
        let p = program(&format!("struct S {{ byte_order {order}, v: f64 }}"));
        let entry = p.entry("S").unwrap();
        let v = f64::from_bits(bits);
        let bytes = entry.encode(&one(Value::Float(v))).unwrap();
        let expected = if big { bits.to_be_bytes() } else { bits.to_le_bytes() };
        prop_assert_eq!(&bytes[..], &expected[..]);
        let Value::Struct(s) = entry.decode(bytes).unwrap() else { unreachable!() };
        let Some(Value::Float(back)) = s.get("v") else { unreachable!() };
        prop_assert_eq!(back.to_bits(), bits);
    }

    /// Bit fields of any widths pack into exactly the bits they take,
    /// in either bit order.
    #[test]
    fn bit_fields_pack_and_unpack(
        fields in prop::collection::vec((1u32..=24, any::<u32>()), 1..12),
        lsb in any::<bool>(),
    ) {
        let total: u32 = fields.iter().map(|(w, _)| w).sum();
        let pad = (8 - total % 8) % 8;
        let mut src = format!("struct S {{ bit_order {}, ", if lsb { "lsb" } else { "msb" });
        let mut value = StructValue::new();
        for (i, (width, raw)) in fields.iter().enumerate() {
            src += &format!("f{i}: bits({width}), ");
            value.insert(&format!("f{i}"), Value::Int((raw & ((1 << width) - 1)) as i128));
        }
        if pad > 0 {
            src += &format!("_: u{pad} = 0, ");
        }
        src += "}";
        let p = program(&src);
        let entry = p.entry("S").unwrap();
        let bytes = entry.encode(&Value::Struct(value.clone())).unwrap();
        prop_assert_eq!(bytes.len() as u32, (total + pad) / 8);
        prop_assert_eq!(entry.decode(bytes).unwrap(), Value::Struct(value));
    }

    /// Prefixed and terminated bytes round-trip; a terminator inside
    /// the data is refused rather than written ambiguously.
    #[test]
    fn framed_bytes_round_trip(data in prop::collection::vec(any::<u8>(), 0..300)) {
        let p = program(
            "struct P { byte_order big, v: bytes prefix u16 }
             struct T { v: bytes terminated b\"\\0\" }",
        );
        let value = one(Value::bytes(data.clone()));
        let prefixed = p.entry("P").unwrap();
        let bytes = prefixed.encode(&value).unwrap();
        prop_assert_eq!(bytes.len(), data.len() + 2);
        prop_assert_eq!(prefixed.decode(bytes).unwrap(), value.clone());
        let terminated = p.entry("T").unwrap();
        match terminated.encode(&value) {
            Ok(bytes) => {
                prop_assert!(!data.contains(&0));
                prop_assert_eq!(terminated.decode(bytes).unwrap(), value);
            }
            Err(_) => prop_assert!(data.contains(&0)),
        }
    }
}

// -- Robustness ----------------------------------------------------------

fn formats_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formats")
}

const FORMAT_COUNT: usize = 13;

/// Each format schema, its root type and arguments, and a fixture.
fn formats() -> Vec<(Program, &'static str, Vec<Value>, Vec<u8>)> {
    let cases: [(&str, &str, Vec<Value>, &str); FORMAT_COUNT] = [
        ("elf", "Elf", vec![], "elf64le.bin"),
        ("elf", "Elf", vec![], "elf32be.bin"),
        ("zip", "Zip", vec![], "archive.zip"),
        ("pcapng", "Pcapng", vec![], "capture.pcapng"),
        ("tiff", "Tiff", vec![], "image.tiff"),
        ("mp4", "Mp4", vec![], "clip.mp4"),
        (
            "sqlite",
            "Table",
            vec![Value::Int(2), Value::Int(1024), Value::Int(1024)],
            "database.sqlite",
        ),
        (
            "sqlite",
            "Table",
            vec![Value::Int(3), Value::Int(512), Value::Int(512)],
            "index.sqlite",
        ),
        ("png", "Png", vec![], "image.png"),
        ("gif", "Gif", vec![], "animation.gif"),
        ("wav", "Wav", vec![], "audio.wav"),
        ("tar", "Tar", vec![], "archive.tar"),
        ("gzip", "Gzip", vec![], "notes.txt.gz"),
    ];
    cases
        .into_iter()
        .map(|(schema, root, args, fixture)| {
            let src =
                std::fs::read_to_string(formats_dir().join(format!("{schema}.binal"))).unwrap();
            let data = std::fs::read(formats_dir().join("fixtures").join(fixture)).unwrap();
            (program(&src), root, args, data)
        })
        .collect()
}

/// A corruption of a fixture: some bytes overwritten, and possibly cut.
fn corruption() -> impl Strategy<Value = (usize, Vec<(usize, u8)>, Option<usize>)> {
    (
        0usize..FORMAT_COUNT,
        prop::collection::vec((any::<usize>(), any::<u8>()), 1..8),
        prop::option::of(any::<usize>()),
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Decoding a corrupted file returns a value or an error; it never
    /// panics, overflows the stack, or runs away. What it does accept
    /// re-encodes without panicking.
    #[test]
    fn corrupt_inputs_never_panic((which, edits, cut) in corruption()) {
        thread_local! {
            static FORMATS: Vec<(Program, &'static str, Vec<Value>, Vec<u8>)> = formats();
        }
        FORMATS.with(|formats| {
            let (p, root, args, data) = &formats[which];
            let mut data = data.clone();
            for (at, byte) in edits {
                let i = at % data.len();
                data[i] = byte;
            }
            if let Some(cut) = cut {
                data.truncate(cut % (data.len() + 1));
            }
            let entry = p.entry(root).unwrap().with_args(args.clone()).unwrap();
            if let Ok((value, _)) = entry.decode_prefix(data.clone()) {
                let _ = entry.encode(&value);
            }
            if let Ok(mut doc) = entry.open(data) {
                let _ = doc.resolve_all();
                let _ = entry.encode_document(&mut doc);
            }
        });
    }

    /// Arbitrary bytes against every format: never a panic.
    #[test]
    fn arbitrary_bytes_never_panic(which in 0usize..FORMAT_COUNT, data in prop::collection::vec(any::<u8>(), 0..512)) {
        thread_local! {
            static FORMATS: Vec<(Program, &'static str, Vec<Value>, Vec<u8>)> = formats();
        }
        FORMATS.with(|formats| {
            let (p, root, args, _) = &formats[which];
            let entry = p.entry(root).unwrap().with_args(args.clone()).unwrap();
            let _ = entry.decode_prefix(data);
        });
    }
}
