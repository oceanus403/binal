//! Behavioral tests: one or more per documented rule of the runtime.

use binal_core::{ErrorKind, Program, StructValue, Value};

fn program(src: &str) -> Program {
    Program::from_source(src).unwrap_or_else(|e| panic!("{}", e.render(src)))
}

fn s() -> StructValue {
    StructValue::new()
}

fn b(data: &[u8]) -> Value {
    Value::bytes(data.to_vec())
}

#[track_caller]
fn round_trip(p: &Program, ty: &str, value: Value, expected: &[u8]) -> Value {
    let entry = p.entry(ty).unwrap();
    let bytes = entry
        .encode(&value)
        .unwrap_or_else(|e| panic!("encode: {e}"));
    assert_eq!(bytes, expected, "encoded bytes");
    entry
        .decode(bytes)
        .unwrap_or_else(|e| panic!("decode: {e}"))
}

#[test]
fn until_reads_fields_the_value_leaves_out() {
    let chunk = |data: &'static [u8]| Value::from(s().with("data", Value::bytes(data)));
    let list = |items: Vec<Value>| Value::from(s().with("items", Value::Array(items.into())));
    // The second length is known only once the element is written.
    for length in ["sizeof(data) - 1", "offsetof(end) - offsetof(data) - 1"] {
        let p = program(&format!(
            "struct S {{ items: [Chunk; until it.length == 0] }}
             struct Chunk {{ length: u8 = {length}, data: bytes prefix u8, end: u8 = 9 }}"
        ));
        let entry = p.entry("S").unwrap();
        let good = list(vec![chunk(b"ab"), chunk(b"")]);
        let bytes = entry.encode(&good).unwrap();
        assert_eq!(bytes[0], 2, "{length}");
        entry.decode(bytes).unwrap();
        for bad in [vec![chunk(b"ab")], vec![chunk(b""), chunk(b"")]] {
            let e = entry.encode(&list(bad)).unwrap_err();
            assert!(matches!(e.kind, ErrorKind::Constraint(_)), "{e}");
        }
    }
}

#[test]
fn malformed_string_literals_are_errors() {
    for (literal, message) in [
        (r#"""#, "unterminated string literal"),
        (r#""\q""#, r"unknown escape `\q`"),
        (r#""\é""#, r"unknown escape `\é`"),
        (r#""\xé""#, r"`\x` needs two hex digits"),
        (r#""\x1é""#, r"`\x` needs two hex digits"),
        (r#""\x+f""#, r"`\x` needs two hex digits"),
        ("\"\\", "unterminated string literal"),
    ] {
        let source = format!("struct S {{ a: bytes size 1 where a == b{literal}");
        let error = Program::from_source(&source).err().unwrap();
        assert_eq!(error.message, message);
        error.render(&source);
    }
}

#[test]
fn integers_byte_orders_and_bits() {
    let p =
        program("struct S { byte_order little, a: u16, b: u16be, c: i24, d: u3, e: u5, f: u128 }");
    let max = Value::from_bigint(num_bigint::BigInt::from(u128::MAX));
    let v = Value::from(
        s().with("a", 0x0102)
            .with("b", 0x0304)
            .with("c", -2)
            .with("d", 5)
            .with("e", 1)
            .with("f", max.clone()),
    );
    let mut expected = vec![0x02, 0x01, 0x03, 0x04, 0xfe, 0xff, 0xff, 0b1010_0001];
    expected.extend([0xff; 16]);
    let back = round_trip(&p, "S", v.clone(), &expected);
    assert_eq!(back, v);
}

#[test]
fn byte_order_is_required_for_multibyte_values() {
    let p = program("struct S { a: u16 }");
    let e = p.entry("S").unwrap().decode(vec![0, 1]).unwrap_err();
    assert!(e.to_string().contains("no byte order"), "{e}");
}

#[test]
fn byte_order_can_depend_on_data() {
    let p = program(
        r#"struct T { mark: bytes size 2, byte_order mark == b"II" ? little : big, n: u16 }"#,
    );
    let e = p.entry("T").unwrap();
    assert_eq!(
        e.decode(b"II\x01\x00".to_vec()).unwrap().get("n"),
        Some(&Value::Int(1))
    );
    assert_eq!(
        e.decode(b"MM\x01\x00".to_vec()).unwrap().get("n"),
        Some(&Value::Int(256))
    );
}

#[test]
fn byte_order_is_inherited_by_nested_types() {
    let p = program("struct Inner { x: u16 } struct Outer { byte_order little, inner: Inner }");
    let v = p.entry("Outer").unwrap().decode(vec![1, 0]).unwrap();
    assert_eq!(v.get("inner").unwrap().get("x"), Some(&Value::Int(1)));
}

#[test]
fn computed_length_from_the_value() {
    let p = program("struct P { byte_order big, n: u16 = sizeof(data), data: bytes size n }");
    let back = round_trip(&p, "P", s().with("data", b(b"abc")).into(), b"\x00\x03abc");
    assert_eq!(back.get("n"), Some(&Value::Int(3)));
}

#[test]
fn computed_length_is_backpatched_when_it_needs_layout() {
    let p = program(
        "struct Body { byte_order big, a: u32, tail: bytes }
         struct Box { byte_order big, size: u32 = sizeof(body) + 8, kind: bytes size 4, body: Body size size - 8 }",
    );
    let v = s()
        .with("kind", b(b"moov"))
        .with("body", s().with("a", 7).with("tail", b(b"xy")));
    round_trip(
        &p,
        "Box",
        v.into(),
        b"\x00\x00\x00\x0emoov\x00\x00\x00\x07xy",
    );
}

#[test]
fn given_computed_value_must_match() {
    let p = program("struct P { byte_order big, n: u16 = sizeof(data), data: bytes size n }");
    let e = p
        .entry("P")
        .unwrap()
        .encode(&s().with("n", 9).with("data", b(b"abc")).into())
        .unwrap_err();
    assert!(matches!(e.kind, ErrorKind::Mismatch { .. }), "{e}");
    assert_eq!(e.path, "n");
    // A correct given value is accepted.
    p.entry("P")
        .unwrap()
        .encode(&s().with("n", 3).with("data", b(b"abc")).into())
        .unwrap();
}

#[test]
fn computed_value_is_verified_on_decode() {
    let p = program("struct P { byte_order big, n: u16 = sizeof(data), data: bytes size 3 }");
    let e = p
        .entry("P")
        .unwrap()
        .decode(b"\x00\x04abc".to_vec())
        .unwrap_err();
    assert!(matches!(e.kind, ErrorKind::Mismatch { .. }), "{e}");
}

#[test]
fn checksum_over_earlier_and_later_fields() {
    let p = program(
        "struct F { byte_order little, crc: u32 = crc32(bytesof(len, data)), len: u8 = sizeof(data), data: bytes size len }",
    );
    let bytes = p
        .entry("F")
        .unwrap()
        .encode(&s().with("data", b(b"123456789")).into())
        .unwrap();
    let crc = crc::Crc::<u32>::new(&crc::CRC_32_ISO_HDLC).checksum(b"\x09123456789");
    assert_eq!(&bytes[..4], &crc.to_le_bytes());
    p.entry("F").unwrap().decode(bytes.clone()).unwrap();
    let mut corrupt = bytes;
    corrupt[6] ^= 1;
    let e = p.entry("F").unwrap().decode(corrupt).unwrap_err();
    assert_eq!(e.path, "crc");
}

#[test]
fn positioned_fields_do_not_move_the_cursor() {
    let p = program(
        "struct S { byte_order big, off: u8, n: u8, data: bytes size n at off, after: u8 }",
    );
    let v = p
        .entry("S")
        .unwrap()
        .decode(vec![4, 2, 9, 0, b'h', b'i'])
        .unwrap();
    assert_eq!(v.get("data"), Some(&b(b"hi")));
    assert_eq!(v.get("after"), Some(&Value::Int(9)));
}

#[test]
fn allocated_fields_are_placed_after_everything_else() {
    let p = program(
        "struct S { byte_order big, off: u16 = offsetof(data), n: u8 = sizeof(data), data: bytes size n at off, trailer: u8 }",
    );
    let v = s().with("data", b(b"xyz")).with("trailer", 0xee);
    round_trip(&p, "S", v.into(), b"\x00\x04\x03\xeexyz");
}

#[test]
fn explicit_positions_are_honoured_and_gaps_are_zero() {
    let p = program("struct S { byte_order big, a: u8, b: u8 at 4 }");
    round_trip(
        &p,
        "S",
        s().with("a", 1).with("b", 2).into(),
        &[1, 0, 0, 0, 2],
    );
}

#[test]
fn overlapping_positioned_values_must_agree() {
    let p = program("struct S { byte_order big, a: u16, b: u8 at 1 }");
    let e = p
        .entry("S")
        .unwrap()
        .encode(&s().with("a", 0x0102).with("b", 3).into())
        .unwrap_err();
    assert!(e.to_string().contains("overlapping"), "{e}");
    // Agreeing overlap is fine: the same byte read twice.
    p.entry("S")
        .unwrap()
        .encode(&s().with("a", 0x0102).with("b", 2).into())
        .unwrap();
}

#[test]
fn cyclic_references_are_rejected() {
    let p = program("struct Node { byte_order big, next: u8, child: Node at next if next != 0 }");
    let e = p
        .entry("Node")
        .unwrap()
        .decode_prefix(vec![1, 1])
        .unwrap_err();
    assert!(e.to_string().contains("cyclic"), "{e}");
    // A chain that ends is fine.
    let (v, _) = p
        .entry("Node")
        .unwrap()
        .decode_prefix(vec![1, 2, 0])
        .unwrap();
    assert!(
        v.get("child")
            .unwrap()
            .get("child")
            .unwrap()
            .get("child")
            .unwrap()
            .is_none()
    );
}

#[test]
fn conditions_make_fields_absent() {
    let p = program("struct S { has: bool, x: u8 if has }");
    round_trip(
        &p,
        "S",
        s().with("has", false).with("x", Value::None).into(),
        &[0],
    );
    round_trip(&p, "S", s().with("has", true).with("x", 7).into(), &[1, 7]);
    let e = p
        .entry("S")
        .unwrap()
        .encode(&s().with("has", false).with("x", 7).into())
        .unwrap_err();
    assert!(e.to_string().contains("must be absent"), "{e}");
    let e = p
        .entry("S")
        .unwrap()
        .encode(&s().with("has", true).into())
        .unwrap_err();
    assert!(e.to_string().contains("required"), "{e}");
}

#[test]
fn frames() {
    let p = program(
        r#"struct S {
            byte_order big,
            a: str prefix u8,
            b: str(utf16le) terminated b"\x00\x00",
            c: bytes padded 4 with 32,
            d: str terminated 0,
            e: bytes size 2,
            rest: bytes,
        }"#,
    );
    let v = s()
        .with("a", "hi")
        .with("b", "\u{00e9}x")
        .with("c", b(b"ab"))
        .with("d", "z")
        .with("e", b(b"!!"))
        .with("rest", b(b"end"));
    let back = round_trip(
        &p,
        "S",
        v.clone().into(),
        b"\x02hi\xe9\x00x\x00\x00\x00ab  z\x00!!end",
    );
    assert_eq!(back, v.into());
}

#[test]
fn utf16_terminator_is_matched_at_code_units() {
    // 0x0100 then 0x0041: the bytes `00 01 00 41 00 00` contain `00 00`
    // only at an even offset at the end.
    let p = program(r#"struct S { t: str(utf16be) terminated b"\x00\x00" }"#);
    let v = p
        .entry("S")
        .unwrap()
        .decode(vec![0x01, 0x00, 0x00, 0x41, 0, 0])
        .unwrap();
    assert_eq!(v.get("t"), Some(&Value::Str("\u{100}A".into())));
}

#[test]
fn framed_values_must_fill_their_region() {
    let p = program("struct Inner { a: u8 } struct S { inner: Inner size 2 }");
    let e = p.entry("S").unwrap().decode(vec![1, 2]).unwrap_err();
    assert!(
        matches!(
            e.kind,
            ErrorKind::RegionMismatch {
                expected: 2,
                actual: 1
            }
        ),
        "{e}"
    );
}

#[test]
fn arrays() {
    let p = program(
        "struct S {
            byte_order big,
            n: u8 = len(fixed),
            fixed: [u16; n],
            prefixed: [u8; prefix u8],
            until: [u8; until it == 0],
            term: [u8; terminated 255],
            rest: [u16; rest],
        }",
    );
    let arr = |xs: &[i128]| Value::Array(xs.iter().map(|&x| Value::Int(x)).collect());
    let v = s()
        .with("fixed", arr(&[1, 2]))
        .with("prefixed", arr(&[9]))
        .with("until", arr(&[4, 0]))
        .with("term", arr(&[3]))
        .with("rest", arr(&[7]));
    round_trip(
        &p,
        "S",
        v.into(),
        &[2, 0, 1, 0, 2, 1, 9, 4, 0, 3, 255, 0, 7],
    );
    let e = p
        .entry("S")
        .unwrap()
        .encode(
            &s().with("fixed", arr(&[]))
                .with("prefixed", arr(&[]))
                .with("until", arr(&[0, 0]))
                .with("term", arr(&[]))
                .with("rest", arr(&[]))
                .into(),
        )
        .unwrap_err();
    assert!(e.to_string().contains("stop there"), "{e}");
}

#[test]
fn array_counts_are_limited_before_allocation() {
    let p = program("struct S { byte_order big, n: u32, items: [u8; n] }");
    let e = p
        .entry("S")
        .unwrap()
        .decode(vec![0xff, 0xff, 0xff, 0xff])
        .unwrap_err();
    assert!(
        matches!(
            e.kind,
            ErrorKind::Limit {
                limit: "max_collection_size",
                ..
            }
        ),
        "{e}"
    );
}

#[test]
fn enums_and_match() {
    let p = program(
        "enum Kind: u8 { data = 1, ack = 2 }
         open enum Code: u8 { ok = 0 }
         struct Data { byte_order big, len: u16 = sizeof(payload), payload: bytes size len }
         struct Msg {
            kind: Kind,
            code: Code,
            body: match kind { Kind.data => Data, Kind.ack => u8 },
         }",
    );
    let e = p.entry("Msg").unwrap();
    let v = e.decode(vec![1, 7, 0, 1, b'x']).unwrap();
    assert_eq!(v.get("kind").unwrap().to_string(), "data");
    assert_eq!(v.get("code").unwrap().as_int(), Some(7));
    assert_eq!(e.encode(&v).unwrap(), [1, 7, 0, 1, b'x']);
    let err = e.decode(vec![3, 0, 0]).unwrap_err();
    assert!(
        err.to_string().contains("not a value of enum `Kind`"),
        "{err}"
    );
}

#[test]
fn params_and_aliases() {
    let p = program(
        "type Word(wide: bool) = match wide { true => u64, false => u32 }
         struct Header(wide: bool) { byte_order little, entry: Word(wide) }
         struct File { class: u8, header: Header(class == 2) }",
    );
    let e = p.entry("File").unwrap();
    assert_eq!(
        e.decode(vec![1, 5, 0, 0, 0])
            .unwrap()
            .get("header")
            .unwrap()
            .get("entry"),
        Some(&Value::Int(5))
    );
    assert_eq!(
        e.decode(vec![2, 5, 0, 0, 0, 0, 0, 0, 0])
            .unwrap()
            .get("header")
            .unwrap()
            .get("entry"),
        Some(&Value::Int(5))
    );
}

#[test]
fn element_index_in_arguments() {
    let p = program(
        "struct Item(i: int) { v: u8 = i * 2 }
         struct S { items: [Item(index()); 3] }",
    );
    round_trip(
        &p,
        "S",
        s().with(
            "items",
            Value::from(vec![s().into(), s().into(), s().into()]),
        )
        .into(),
        &[0, 2, 4],
    );
}

#[test]
fn checks() {
    let p = program(
        "struct S { level: u8 where level <= 100, name: bytes size 2 where name != b\"xx\" }",
    );
    let e = p.entry("S").unwrap();
    e.decode(vec![100, b'o', b'k']).unwrap();
    let err = e.decode(vec![101, b'o', b'k']).unwrap_err();
    assert!(
        matches!(err.kind, ErrorKind::CheckFailed(ref c) if c == "level <= 100"),
        "{err}"
    );
    assert_eq!(err.path, "level");
    let err = e
        .encode(&s().with("level", 1).with("name", b(b"xx")).into())
        .unwrap_err();
    assert_eq!(err.path, "name");
}

#[test]
fn anonymous_fields_are_hidden_and_computed() {
    let p = program("struct S { a: u8, _: bytes size 3 = zeros(3), b: u8 }");
    let v = round_trip(
        &p,
        "S",
        s().with("a", 1).with("b", 2).into(),
        &[1, 0, 0, 0, 2],
    );
    assert_eq!(v.as_struct().unwrap().len(), 2);
    let e = p
        .entry("S")
        .unwrap()
        .decode(vec![1, 0, 9, 0, 2])
        .unwrap_err();
    assert_eq!(e.path, "_");
}

#[test]
fn alignment() {
    let p = program("struct S { a: u8, b: u8 align 4 }");
    round_trip(
        &p,
        "S",
        s().with("a", 1).with("b", 2).into(),
        &[1, 0, 0, 0, 2],
    );
    let e = p
        .entry("S")
        .unwrap()
        .decode(vec![1, 0, 5, 0, 2])
        .unwrap_err();
    assert!(e.to_string().contains("padding"), "{e}");
}

#[test]
fn bit_orders() {
    let p = program("struct S { bit_order lsb, a: u3, b: u5 } struct M { a: u3, b: u5 }");
    round_trip(
        &p,
        "S",
        s().with("a", 0b101).with("b", 0b00011).into(),
        &[0b0001_1101],
    );
    round_trip(
        &p,
        "M",
        s().with("a", 0b101).with("b", 0b00011).into(),
        &[0b1010_0011],
    );
}

#[test]
fn bit_order_change_aligns_and_is_restored() {
    let p = program("struct L { bit_order lsb, x: u4 } struct S { a: u4, l: L, b: u4 }");
    // a fills the high nibble of byte 0; entering L aligns; leaving L aligns again.
    round_trip(
        &p,
        "S",
        s().with("a", 0xf)
            .with("l", s().with("x", 1))
            .with("b", 0xa)
            .into(),
        &[0xf0, 0x01, 0xa0],
    );
}

#[test]
fn field_spans_start_after_alignment() {
    let p = program("struct S { a: u4, b: u8, at_b: u8 = offsetof(b) }");
    let v = p.entry("S").unwrap().decode(vec![0xf0, 7, 1]).unwrap();
    assert_eq!(v.get("at_b"), Some(&Value::Int(1)));
}

#[test]
fn varints() {
    let p = program("struct S { a: uleb128, b: sleb128, c: vlq, d: zigzag32, e: sqlite_varint }");
    let v = s()
        .with("a", 300)
        .with("b", -2)
        .with("c", 128)
        .with("d", -1)
        .with("e", 240);
    round_trip(
        &p,
        "S",
        v.into(),
        &[0xac, 0x02, 0x7e, 0x81, 0x00, 0x01, 0x81, 0x70],
    );
}

#[test]
fn floats() {
    let p = program("struct S { byte_order little, a: f32, b: f64be, c: f16, d: bf16 }");
    let v = s()
        .with("a", 1.5)
        .with("b", -2.0)
        .with("c", 0.5)
        .with("d", 1.0);
    let back = round_trip(
        &p,
        "S",
        v.clone().into(),
        &[
            0, 0, 0xc0, 0x3f, 0xc0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x38, 0x80, 0x3f,
        ],
    );
    assert_eq!(back, v.into());
    let e = p
        .entry("S")
        .unwrap()
        .encode(
            &s().with("a", 1e300)
                .with("b", 0.0)
                .with("c", 0.0)
                .with("d", 0.0)
                .into(),
        )
        .unwrap_err();
    assert!(e.to_string().contains("out of range"), "{e}");
}

#[test]
fn incomplete_input_is_distinguished_from_invalid_input() {
    let p = program("struct S { byte_order big, a: u32 } struct T { a: S size 2 }");
    assert!(
        p.entry("S")
            .unwrap()
            .decode(vec![1, 2])
            .unwrap_err()
            .is_incomplete()
    );
    // Running out of a region is malformed data, not missing data.
    let e = p.entry("T").unwrap().decode(vec![1, 2]).unwrap_err();
    assert!(!e.is_incomplete(), "{e}");
}

#[test]
fn trailing_bytes_are_rejected_by_decode_but_reported_by_prefix() {
    let p = program("struct S { a: u8 }");
    let e = p.entry("S").unwrap();
    assert!(
        e.decode(vec![1, 2])
            .unwrap_err()
            .to_string()
            .contains("1 bytes follow")
    );
    assert_eq!(e.decode_prefix(vec![1, 2]).unwrap().1, 1);
}

#[test]
fn errors_carry_paths_and_offsets() {
    let p =
        program("struct Inner { byte_order big, x: u8, y: bool } struct S { items: [Inner; 2] }");
    let e = p.entry("S").unwrap().decode(vec![0, 1, 0, 2]).unwrap_err();
    assert_eq!(e.path, "items[1].y");
    assert_eq!(e.offset, Some(3));
}

#[test]
fn nesting_depth_is_limited() {
    let p = program("struct N { more: bool, next: N if more }");
    let data = vec![1u8; 2000];
    let e = p.entry("N").unwrap().decode_prefix(data).unwrap_err();
    assert!(
        matches!(
            e.kind,
            ErrorKind::Limit {
                limit: "max_nesting_depth",
                ..
            }
        ),
        "{e}"
    );
}

#[test]
fn decoded_bytes_share_the_input() {
    let p = program("struct S { a: u8, data: bytes }");
    let input = bytes::Bytes::from(vec![1u8, 2, 3, 4]);
    let v = p.entry("S").unwrap().decode(input.clone()).unwrap();
    let Some(Value::Bytes(data)) = v.get("data") else {
        panic!()
    };
    assert_eq!(data.as_ptr(), input[1..].as_ptr());
}

#[test]
fn inflate_and_rfind() {
    let p = program(
        "struct S { tag: bytes size 2, data: bytes where crc32(inflate(data)) == 907060870 }
         struct E { end: u8 at rfind(b\"!\"), body: bytes }",
    );
    let mut z = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut z, b"hello").unwrap();
    let mut input = b"zz".to_vec();
    input.extend(z.finish().unwrap());
    p.entry("S").unwrap().decode(input).unwrap();
    let v = p.entry("E").unwrap().decode(b"ab!cd".to_vec()).unwrap();
    assert_eq!(v.get("end"), Some(&Value::Int(b'!' as i128)));
}

#[test]
fn fixed_size() {
    let p = program("struct S { a: u8, b: u4, c: u4, d: u16le } struct D { a: bytes }");
    assert_eq!(p.entry("S").unwrap().fixed_size(), Some(4));
    assert_eq!(p.entry("D").unwrap().fixed_size(), None);
}

#[test]
fn compile_errors_are_precise() {
    let cases = [
        ("struct S { a: u8 if b, b: u8 }", "declared later"),
        ("struct S { a: Missing }", "unknown type `Missing`"),
        ("struct S { a: u8, a: u8 }", "declared twice"),
        (
            "struct S { a: bytes size \"x\" }",
            "is a string, but an integer is needed",
        ),
        ("struct S { a: u8 if it == 1 }", "`it` is only available"),
        ("struct S { _: u8 }", "needs a computed value"),
        (
            "struct S { a: [u8; 2], n: u8 = len(a) + true }",
            "needs an integer",
        ),
        ("type A = B type B = A", "refers to itself"),
        ("struct S { s: str, n: u8 = len(s) }", "ambiguous"),
        ("enum E: u8 { a = 1, b = 1 }", "the same value"),
        ("enum E: u8 { a = 256 }", "does not fit"),
        ("struct S { a: u8, b: u8 if a == 1 == true }", "chained"),
        (
            "struct S { x: P(1) } struct P(a: int, b: int) { }",
            "takes 2 arguments",
        ),
    ];
    for (src, needle) in cases {
        let err = Program::from_source(src).unwrap_err();
        assert!(err.message.contains(needle), "{src}: {}", err.message);
    }
}

#[test]
fn json_form_round_trips() {
    let src = "enum K: u8 { a = 1 } struct S { byte_order big, k: K, n: u16 = sizeof(d), d: bytes size n where n < 10 }";
    let schema = binal_core::parse(src).unwrap();
    let json = serde_json::to_string(&schema).unwrap();
    let from_json = Program::from_json(&json).unwrap();
    assert_eq!(from_json.schema(), &schema);
}

#[test]
fn let_bindings_are_hidden_zero_byte_values() {
    let p = program(
        "struct S { byte_order big, class: u8, let wide = class == 2, a: u64 if wide, b: u32 if !wide }",
    );
    let e = p.entry("S").unwrap();
    let v = e.decode(vec![1, 0, 0, 0, 5]).unwrap();
    assert_eq!(v.get("b"), Some(&Value::Int(5)));
    assert!(
        v.get("wide").is_none(),
        "a let binding is not part of the value"
    );
    assert_eq!(e.encode(&v).unwrap(), [1, 0, 0, 0, 5]);
    let err = Program::from_source("struct S { a: u8, let n = a, x: u8 = sizeof(n) }").unwrap_err();
    assert!(err.message.contains("`let` binding"), "{}", err.message);
}

#[test]
fn encode_over_preserves_unmodelled_bytes() {
    let p = program("struct S { byte_order big, n: u8, data: bytes size 2 at 4 }");
    let original = [1u8, 0xaa, 0xbb, 0xcc, b'h', b'i', 0xdd];
    let e = p.entry("S").unwrap();
    let (mut v, _) = e.decode_prefix(original.to_vec()).unwrap();
    let Value::Struct(sv) = &mut v else { panic!() };
    sv.insert("n", 9);
    let out = e.encode_over(&original, &v).unwrap();
    assert_eq!(out, [9, 0xaa, 0xbb, 0xcc, b'h', b'i', 0xdd]);
}

#[test]
fn sizes_and_offsets_of_every_kind_of_field() {
    let p = program(
        r#"struct S {
            byte_order big,
            v: uleb128, sv: u8 = sizeof(v),
            t: str terminated 0, st: u8 = sizeof(t), ot: u8 = offsetof(t),
            f: [u8; 2], sf: u8 = sizeof(f),
        }"#,
    );
    let v = p
        .entry("S")
        .unwrap()
        .decode(vec![0xac, 0x02, 2, 0, 1, 3, 9, 9, 2])
        .unwrap();
    assert_eq!(
        v.get("st"),
        Some(&Value::Int(1)),
        "an empty terminated string occupies its terminator"
    );
    assert_eq!(v.get("ot"), Some(&Value::Int(3)));
}

#[test]
fn either_decodes_the_first_alternative_that_fits_and_encodes_the_named_one() {
    let p = program(
        "struct A { tag: u8 where tag == 1, x: u8 } struct B { tag: u8 where tag == 2, y: u16le }
         struct S { item: either(A, B) }",
    );
    let e = p.entry("S").unwrap();
    let v = e.decode(vec![2, 5, 0]).unwrap();
    assert_eq!(
        v.get("item").unwrap().as_struct().unwrap().type_name(),
        Some("B")
    );
    assert_eq!(e.encode(&v).unwrap(), [2, 5, 0]);
    let err = e.decode(vec![3, 0]).unwrap_err();
    assert!(err.to_string().contains("no alternative"), "{err}");
    let untyped: Value = s().with("item", s().with("tag", 1).with("x", 1)).into();
    assert!(
        e.encode(&untyped)
            .unwrap_err()
            .to_string()
            .contains("names its type")
    );
    let typed: Value = s()
        .with(
            "item",
            StructValue::of_type("A").with("tag", 1).with("x", 9),
        )
        .into();
    assert_eq!(e.encode(&typed).unwrap(), [1, 9]);
}

#[test]
fn register_bits_stored_in_a_little_endian_word() {
    // Fields packed msb-first into a 16-bit little-endian register.
    let p =
        program("struct Bits { a: u4, b: u12 } struct Reg { bits: space(reverse) Bits size 2 }");
    let e = p.entry("Reg").unwrap();
    let v = e.decode(vec![0x34, 0x12]).unwrap();
    assert_eq!(v.get("bits").unwrap().get("a"), Some(&Value::Int(1)));
    assert_eq!(v.get("bits").unwrap().get("b"), Some(&Value::Int(0x234)));
    assert_eq!(e.encode(&v).unwrap(), [0x34, 0x12]);
}

#[test]
fn host_functions_and_conversions() {
    use binal_core::{Host, HostScope, HostValue, schema::*};
    use std::sync::Arc;

    // A host that doubles a field (function 0) and stores its objects,
    // `Celsius` floats, as hundredths (codec 0).
    struct Celsius(f64);
    struct Test;
    impl Host for Test {
        fn evaluate(&self, _: u32, _: Vec<Value>, scope: &HostScope) -> Result<Value, String> {
            let n = scope
                .values
                .iter()
                .find(|(k, _)| &**k == "n")
                .unwrap()
                .1
                .as_int()
                .unwrap();
            Ok(Value::Int(n * 2))
        }
        fn decode(&self, _: u32, stored: Value, _: &HostScope) -> Result<Value, String> {
            Ok(Value::Host(HostValue(Arc::new(Celsius(
                stored.as_int().unwrap() as f64 / 100.0,
            )))))
        }
        fn encode(&self, _: u32, value: &Value, _: &HostScope) -> Result<Value, String> {
            let Value::Host(h) = value else {
                return Err("not a host value".into());
            };
            let c = h.0.downcast_ref::<Celsius>().ok_or("not Celsius")?;
            Ok(Value::Int((c.0 * 100.0).round() as i128))
        }
    }
    let mut schema =
        binal_core::parse("struct S { byte_order big, n: u8, data: bytes size n, t: u8 }").unwrap();
    let TypeBody::Struct(st) = &mut schema.types[0].body else {
        panic!()
    };
    let Member::Field(data) = &mut st.members[2] else {
        panic!()
    };
    data.ty = Type::Bytes.framed(Frame::Size(Expr::Host {
        function: 0,
        args: vec![],
    }));
    let Member::Field(t) = &mut st.members[3] else {
        panic!()
    };
    t.ty = Type::Host {
        codec: 0,
        storage: Box::new(Type::Int(IntType {
            bits: 16,
            signed: true,
            byte_order: None,
        })),
    };
    let p = binal_core::compile(&schema).unwrap();
    let e = p.entry("S").unwrap().with_host(Arc::new(Test));
    let v = e.decode(vec![2, 1, 2, 3, 4, 0x09, 0xc4]).unwrap();
    assert_eq!(v.get("data"), Some(&b(&[1, 2, 3, 4])));
    let Some(Value::Host(h)) = v.get("t") else {
        panic!()
    };
    assert_eq!(h.0.downcast_ref::<Celsius>().unwrap().0, 25.0);
    assert_eq!(e.encode(&v).unwrap(), [2, 1, 2, 3, 4, 0x09, 0xc4]);
    // Without the host, the schema cannot run.
    assert!(
        p.entry("S")
            .unwrap()
            .decode(vec![2, 1, 2, 3, 4, 0, 0])
            .is_err()
    );
}

// -- Portability ---------------------------------------------------------

#[test]
fn host_parts_are_listed_where_they_are() {
    let p = program(
        "struct S {
            a: host(0, bytes size 4),
            n: u8 = host(1, a),
            let m = host(2),
            b: bytes size m,
        }
        type T = [host(3, u8); 2]
        struct Plain { x: u8, y: [u16be; x] }",
    );
    let parts: Vec<String> = p
        .schema()
        .host_parts()
        .iter()
        .map(|h| h.to_string())
        .collect();
    assert_eq!(
        parts,
        [
            "S.a: host conversion 0",
            "S.n: host function 1",
            "S.m: host function 2",
            "T: host conversion 3",
        ]
    );
    assert!(!p.schema().is_portable());
    assert!(
        program("struct Plain { x: u8, y: [u16be; x] }")
            .schema()
            .is_portable()
    );
}

#[test]
fn a_schema_states_its_version() {
    let p = program("struct S { x: u8 }");
    let json: serde_json::Value = serde_json::from_str(&p.schema().to_json()).unwrap();
    assert_eq!(json["version"], 1);
    // Without a version, a schema is version 1.
    let unversioned = r#"{"types": [{"name": "S", "body": {"struct": {"members": []}}}]}"#;
    assert!(Program::from_json(unversioned).is_ok());
    let future = r#"{"version": 2, "types": []}"#;
    let err = Program::from_json(future).unwrap_err();
    assert!(err.to_string().contains("version 2"), "{err}");
}

#[test]
fn an_enum_given_by_name_is_its_variant_to_expressions() {
    let p = program(
        "enum Kind: u8 { data = 1, ping = 2 }
         struct M { kind: Kind, extra: u8 if kind == Kind.data }",
    );
    let m = p.entry("M").unwrap();
    let named = s().with("kind", "data").with("extra", Value::Int(7));
    assert_eq!(m.encode(&named.into()).unwrap(), [1, 7]);
    let ping = s().with("kind", "ping");
    assert_eq!(m.encode(&ping.into()).unwrap(), [2]);
}

#[test]
fn nesting_beyond_the_limit_is_a_schema_error_not_a_crash() {
    let too_deep = [
        format!(
            "struct S {{ n: u8, b: bytes size {} }}",
            vec!["n"; 20_000].join(" + ")
        ),
        format!(
            "struct S {{ n: u8, b: bytes size {}n{} }}",
            "(".repeat(100_000),
            ")".repeat(100_000)
        ),
        format!(
            "struct S {{ n: u8, b: bytes size {}n }}",
            "-".repeat(100_000)
        ),
        format!(
            "struct S {{ a: {}u8{} }}",
            "[".repeat(100_000),
            "; 1]".repeat(100_000)
        ),
    ];
    for src in &too_deep {
        let err = Program::from_source(src).unwrap_err();
        assert!(
            err.to_string().contains("nests more than 256 levels"),
            "{err}"
        );
    }
    // Ordinary nesting is unaffected.
    let fine = format!(
        "struct S {{ n: u8, b: bytes size {} }}",
        vec!["n"; 100].join(" + ")
    );
    let p = program(&fine);
    let v = p.entry("S").unwrap().decode(vec![0]).unwrap();
    assert_eq!(v.get("b"), Some(&Value::bytes(Vec::new())));
}

#[test]
fn a_field_cannot_be_read_by_way_of_itself() {
    for src in [
        "struct S { a: u8, b: u8 at a + offsetof(b) }",
        "struct S { n: u8, b: bytes size len(b) }",
    ] {
        let err = Program::from_source(src).unwrap_err();
        assert!(
            err.to_string().contains("cannot depend on `b` itself"),
            "{err}"
        );
    }
}

#[test]
fn a_size_known_once_the_whole_input_is_written_reads_here_where_the_field_starts() {
    // A body that runs to a fixed-size trailer, as gzip's does.
    let p = program(
        "struct F { byte_order little, tag: u8, body: bytes size input_size() - here() - 2, tail: u16 }",
    );
    let value = Value::from(
        s().with("tag", Value::Int(7))
            .with("body", b(b"abc"))
            .with("tail", Value::Int(0x0201)),
    );
    round_trip(&p, "F", value, b"\x07abc\x01\x02");
}

#[test]
fn octal_reads_ascii_octal_numbers_as_tar_writes_them() {
    let p = program("struct F { text: bytes size 8, let n = octal(text), data: bytes size n }");
    let v = p
        .entry("F")
        .unwrap()
        .decode(b"0000012\0abcdefghij".to_vec())
        .unwrap();
    assert_eq!(v.get("data"), Some(&b(b"abcdefghij")));
    // Space-padded, as older tars write them.
    let v = p
        .entry("F")
        .unwrap()
        .decode(b"     3 \0xyz".to_vec())
        .unwrap();
    assert_eq!(v.get("data"), Some(&b(b"xyz")));
    assert!(p.entry("F").unwrap().decode(b"0000009\0".to_vec()).is_err());
}
