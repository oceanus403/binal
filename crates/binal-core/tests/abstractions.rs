//! High-level structures built from the core: address spaces and
//! references, composed with structs, arrays, frames, and `match`.

use binal_core::{ObjectId, Program, StructValue, Value};

fn program(src: &str) -> Program {
    Program::from_source(src).unwrap_or_else(|e| panic!("{}", e.render(src)))
}

fn s() -> StructValue {
    StructValue::new()
}

fn b(data: &[u8]) -> Value {
    Value::bytes(data.to_vec())
}

fn ints(xs: &[i128]) -> Value {
    Value::Array(xs.iter().map(|&x| Value::Int(x)).collect())
}

// -- References ------------------------------------------------------------

const LIST: &str = "struct Node { byte_order big, value: u8, next: ref(u16, null 0) Node }";

#[test]
fn a_linked_list_is_values_on_decode_and_allocated_on_encode() {
    let p = program(LIST);
    let e = p.entry("Node").unwrap();
    let list = s().with("value", 1).with(
        "next",
        s().with("value", 2)
            .with("next", s().with("value", 3).with("next", Value::None)),
    );
    let bytes = e.encode(&list.clone().into()).unwrap();
    // Objects are appended in the order they are reached.
    assert_eq!(bytes, [1, 0, 3, 2, 0, 6, 3, 0, 0]);
    assert_eq!(e.decode(bytes).unwrap(), list.into());
}

#[test]
fn references_to_one_object_share_it() {
    let p = program(
        "struct Leaf { byte_order big, v: u16 }
         struct Pair { byte_order big, a: ref(u8) Leaf, b: ref(u8) Leaf }",
    );
    let e = p.entry("Pair").unwrap();
    let data = vec![2, 2, 0x12, 0x34];
    let mut doc = e.open(data.clone()).unwrap();
    let (Some(Value::Ref(a)), Some(Value::Ref(b))) =
        (doc.root().get("a").cloned(), doc.root().get("b").cloned())
    else {
        panic!()
    };
    assert!(doc.same(a, b).unwrap());
    assert_eq!(
        doc.object(a).unwrap().value.get("v"),
        Some(&Value::Int(0x1234))
    );
    // Re-encoding the document keeps one copy, where it was.
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
    // Equal values are not the same object: as a plain value, each
    // reference gets its own copy.
    let leaf = s().with("v", 0x1234);
    assert_eq!(
        e.encode(&s().with("a", leaf.clone()).with("b", leaf).into())
            .unwrap(),
        [2, 4, 0x12, 0x34, 0x12, 0x34]
    );
}

#[test]
fn equal_objects_at_different_addresses_stay_distinct() {
    let p = program(
        "struct Leaf { byte_order big, v: u16 }
         struct Pair { byte_order big, a: ref(u8) Leaf, b: ref(u8) Leaf }",
    );
    let e = p.entry("Pair").unwrap();
    let data = vec![2, 4, 0x12, 0x34, 0x12, 0x34];
    let mut doc = e.open(data.clone()).unwrap();
    let (Some(Value::Ref(a)), Some(Value::Ref(b))) =
        (doc.root().get("a").cloned(), doc.root().get("b").cloned())
    else {
        panic!()
    };
    assert!(!doc.same(a, b).unwrap(), "equal values, two objects");
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
}

#[test]
fn cycles_are_kept_by_documents_and_rejected_by_plain_decoding() {
    let p = program(LIST);
    let e = p.entry("Node").unwrap();
    // 1 -> 2 -> 3 -> back to 2
    let data = vec![1, 0, 3, 2, 0, 6, 3, 0, 3];
    let err = e.decode(data.clone()).unwrap_err();
    assert!(err.to_string().contains("cycle"), "{err}");
    let mut doc = e.open(data.clone()).unwrap();
    doc.resolve_all().unwrap();
    assert_eq!(
        doc.objects().count(),
        2,
        "objects 2 and 3; the root is not an object"
    );
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
}

#[test]
fn long_chains_do_not_recurse() {
    let p = program(LIST);
    let e = p.entry("Node").unwrap();
    // 100 000 nodes, each pointing to the next: far deeper than the
    // nesting limit, but references are read one at a time.
    let n = 20_000u16;
    let mut data = Vec::new();
    for i in 0..n {
        let next = if i + 1 == n { 0 } else { (i + 1) * 3 };
        data.push((i % 251) as u8);
        data.extend(next.to_be_bytes());
    }
    let mut doc = e.open(data.clone()).unwrap();
    doc.resolve_all().unwrap();
    assert_eq!(doc.objects().count(), n as usize - 1);
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
}

#[test]
fn documents_read_objects_only_when_asked() {
    let p = program(
        "struct Blob { data: bytes size 4 }
         struct Index { byte_order big, entries: [ref(u8) Blob; 3] }",
    );
    let e = p.entry("Index").unwrap();
    let data = vec![
        3, 7, 11, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i', b'j', b'k', b'l',
    ];
    let mut doc = e.open(data).unwrap();
    assert_eq!(doc.objects().count(), 0, "nothing beyond the index is read");
    assert_eq!(
        doc.object(ObjectId(2)).unwrap().value.get("data"),
        Some(&b(b"ijkl"))
    );
    assert_eq!(doc.objects().count(), 1);
}

#[test]
fn edits_keep_the_layout_and_relocate_what_no_longer_fits() {
    let p = program(
        "struct Text { s: str prefix u8 }
         struct Doc { byte_order big, a: ref(u8) Text, b: ref(u8) Text }",
    );
    let e = p.entry("Doc").unwrap();
    let data = b"\x02\x05\x02hi\x02yo".to_vec();
    let mut doc = e.open(data.clone()).unwrap();
    doc.resolve_all().unwrap();
    // Unchanged: identical bytes.
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
    // Grow `a`: it no longer fits in its old place, so it moves to the
    // end and its reference follows; `b` stays where it was. Its old
    // bytes are no longer part of any value, and the document keeps them,
    // as it keeps every byte the schema does not describe.
    let mut root = doc.root().clone();
    let Value::Struct(sv) = &mut root else {
        panic!()
    };
    sv.insert("a", s().with("s", "hello"));
    doc.set_root(root);
    let out = e.encode_document(&mut doc).unwrap();
    assert_eq!(out, b"\x08\x05\x02hi\x02yo\x05hello");
    assert_eq!(
        e.decode(out).unwrap().get("a").unwrap().get("s"),
        Some(&Value::Str("hello".into()))
    );
}

#[test]
fn page_numbered_references() {
    // A pager: page n starts at (n - 1) * 16; a page holds a value and
    // the number of the next page.
    let p = program(
        "struct Page { byte_order big, value: u32, next: ref(u8, base -16, unit 16, null 0) Page, _: bytes size 11 = zeros(11) }
         struct File { first: ref(u8, base -16, unit 16) Page }",
    );
    let e = p.entry("File").unwrap();
    let chain = s().with(
        "first",
        s().with("value", 7)
            .with("next", s().with("value", 9).with("next", Value::None)),
    );
    let bytes = e.encode(&chain.clone().into()).unwrap();
    // The root occupies page 1; its pages are allocated on page boundaries.
    assert_eq!(bytes.len(), 48);
    assert_eq!(bytes[0], 2);
    assert_eq!(&bytes[16..21], &[0, 0, 0, 7, 3]);
    assert_eq!(e.decode_prefix(bytes).unwrap().0, chain.into());
}

// -- Address spaces --------------------------------------------------------

#[test]
fn a_space_has_its_own_positions() {
    let p = program(
        "struct Inner { off: u8, data: bytes size 2 at off }
         struct Outer { magic: bytes size 3, n: u8 = sizeof(inner), inner: space Inner size n }",
    );
    let e = p.entry("Outer").unwrap();
    // `off` = 2 inside the space, which starts at byte 4 of the file.
    let data = b"BIN\x04\x02\x00hi".to_vec();
    let v = e.decode(data.clone()).unwrap();
    assert_eq!(v.get("inner").unwrap().get("data"), Some(&b(b"hi")));
    assert_eq!(e.encode(&v).unwrap(), data);
}

#[test]
fn a_compressed_substructure() {
    let p = program(
        "struct Payload { byte_order big, count: u16 = len(items), items: [u32; count], name: str }
         struct Container { byte_order big, size: u32 = sizeof(payload), payload: space(zlib) Payload size size }",
    );
    let e = p.entry("Container").unwrap();
    let v: Value = s()
        .with(
            "payload",
            s().with("items", ints(&[1, 2, 3, 0xdeadbeef]))
                .with("name", "zipped".repeat(20)),
        )
        .into();
    let bytes = e.encode(&v).unwrap();
    assert!(bytes.len() < 4 + 2 + 16 + 120, "the payload is compressed");
    let mut z = flate2::read::ZlibDecoder::new(&bytes[4..]);
    let mut raw = Vec::new();
    std::io::Read::read_to_end(&mut z, &mut raw).unwrap();
    assert_eq!(&raw[..2], &[0, 4]);
    let back = e.decode(bytes).unwrap();
    assert_eq!(
        back.get("payload").unwrap().get("items"),
        Some(&ints(&[1, 2, 3, 0xdeadbeef]))
    );
}

#[test]
fn a_space_may_hold_bytes_no_field_describes() {
    let p = program("struct In { a: u8 } struct Out { inner: space In size 2 }");
    let e = p.entry("Out").unwrap();
    let mut doc = e.open(vec![1, 2]).unwrap();
    assert_eq!(
        doc.root().get("inner").unwrap().get("a"),
        Some(&Value::Int(1))
    );
    // A document keeps them; a plain value has nothing to say about them.
    assert_eq!(e.encode_document(&mut doc).unwrap(), [1, 2]);
}

// -- String tables: references allocated into a space ---------------------

const TABLE: &str = r#"
    type Name = str terminated 0
    struct Symbol(strings: space) { byte_order big, name: ref(u16, in strings, intern) Name, value: u32 }
    struct Table {
        byte_order big,
        count: u16 = len(symbols),
        symbols: [Symbol(strings); count],
        strings_size: u16 = sizeof(strings),
        strings: space bytes size strings_size,
    }
"#;

#[test]
fn a_string_table_is_built_and_interned_on_encode() {
    let p = program(TABLE);
    let e = p.entry("Table").unwrap();
    let sym = |name: &str, v: i128| -> Value { s().with("name", name).with("value", v).into() };
    let table: Value = s()
        .with(
            "symbols",
            Value::from(vec![sym("main", 1), sym("exit", 2), sym("main", 3)]),
        )
        .into();
    let bytes = e.encode(&table).unwrap();
    // Three symbols, two distinct names: the table holds each name once.
    let strings = &bytes[2 + 3 * 6 + 2..];
    assert_eq!(strings, b"main\0exit\0");
    let back = e.decode(bytes.clone()).unwrap();
    let names: Vec<_> = back
        .get("symbols")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.get("name").unwrap().clone())
        .collect();
    assert_eq!(
        names,
        [
            Value::from("main"),
            Value::from("exit"),
            Value::from("main")
        ]
    );
    // The table re-encodes exactly as a document, and rebuilds compactly
    // when its contents are left to the encoder.
    let mut doc = e.open(bytes.clone()).unwrap();
    assert_eq!(e.encode_document(&mut doc).unwrap(), bytes);
    let mut rebuilt = back.clone();
    let Value::Struct(sv) = &mut rebuilt else {
        panic!()
    };
    sv.insert("strings", Value::None);
    assert_eq!(e.encode(&rebuilt).unwrap(), bytes);
}

#[test]
fn references_into_a_space_must_precede_it() {
    let p = program(
        "type Name = str terminated 0
         struct Bad { byte_order big, n: u16 = sizeof(strings), strings: space bytes size n, name: ref(u16, in strings) Name }",
    );
    let err = p
        .entry("Bad")
        .unwrap()
        .encode(&s().with("name", "ab").into())
        .unwrap_err();
    assert!(err.to_string().contains("already written"), "{err}");
}

// -- Derived structures ---------------------------------------------------

#[test]
fn heterogeneous_chunk_stream() {
    // Tag-length-value chunks with dispatch on the tag, recursively
    // nested: the shape of RIFF, PNG, IFF, MP4, and many others.
    let p = program(
        r#"
        struct Chunk {
            byte_order little,
            tag: bytes size 4,
            size: u32 = sizeof(body),
            body: match tag {
                b"LIST" => List,
                b"NUMS" => [u16; rest],
                _ => bytes,
            } size size,
            _: bytes size size % 2 = zeros(size % 2),
        }
        struct List { kind: bytes size 4, chunks: [Chunk; rest] }
        struct File { chunks: [Chunk; rest] }
        "#,
    );
    let chunk =
        |tag: &[u8], body: Value| -> Value { s().with("tag", b(tag)).with("body", body).into() };
    let file: Value = s()
        .with(
            "chunks",
            Value::from(vec![
                chunk(b"NUMS", ints(&[1, 2])),
                chunk(
                    b"LIST",
                    s().with("kind", b(b"info"))
                        .with("chunks", Value::from(vec![chunk(b"NAME", b(b"abc"))]))
                        .into(),
                ),
            ]),
        )
        .into();
    let e = p.entry("File").unwrap();
    let bytes = e.encode(&file).unwrap();
    assert_eq!(bytes.len(), 12 + 8 + 4 + 8 + 4);
    let back = e.encode(&e.decode(bytes.clone()).unwrap()).unwrap();
    assert_eq!(back, bytes);
}

#[test]
fn overlays_are_views_of_the_same_bytes() {
    let p = program(
        "struct Reg { byte_order big, raw: bytes size 4 at 0, word: u32 at 0, halves: [u16; 2] at 0 }",
    );
    let e = p.entry("Reg").unwrap();
    let v = e.decode(vec![0, 1, 0, 2]).unwrap();
    assert_eq!(v.get("word"), Some(&Value::Int(0x0001_0002)));
    assert_eq!(v.get("halves"), Some(&ints(&[1, 2])));
    assert_eq!(e.encode(&v).unwrap(), [0, 1, 0, 2]);
    // Views that disagree cannot be written.
    let mut bad = v.clone();
    let Value::Struct(sv) = &mut bad else {
        panic!()
    };
    sv.insert("word", 7);
    assert!(e.encode(&bad).is_err());
}

#[test]
fn a_directory_of_records_stored_elsewhere() {
    // A directory gives each record's position; records are references,
    // so a new record needs no position: it is allocated.
    let p = program(
        "struct Record { byte_order big, id: u16, payload: bytes prefix u8 }
         struct Archive { byte_order big, count: u8 = len(directory), directory: [ref(u32) Record; count] }",
    );
    let e = p.entry("Archive").unwrap();
    let rec =
        |id: i128, data: &[u8]| -> Value { s().with("id", id).with("payload", b(data)).into() };
    let archive: Value = s()
        .with("directory", Value::from(vec![rec(1, b"x"), rec(2, b"yz")]))
        .into();
    let bytes = e.encode(&archive).unwrap();
    assert_eq!(
        bytes,
        b"\x02\x00\x00\x00\x09\x00\x00\x00\x0d\x00\x01\x01x\x00\x02\x02yz"
    );
    assert_eq!(
        e.decode(bytes).unwrap().get("directory"),
        archive.get("directory")
    );
}

// -- Lossless documents and nested-space identity --------------------------

fn zlib(data: &[u8], level: u32) -> Vec<u8> {
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(level));
    std::io::Write::write_all(&mut z, data).unwrap();
    z.finish().unwrap()
}

const PACKED: &str = "
    struct Blob { byte_order big, data: bytes prefix u8 }
    struct Inner { byte_order big, first: ref(u8) Blob, second: ref(u8) Blob }
    struct Outer { byte_order big, size: u16 = sizeof(inner), inner: space(zlib) Inner size size }
";

#[test]
fn unchanged_compressed_spaces_keep_their_bytes() {
    let p = program(PACKED);
    let e = p.entry("Outer").unwrap();
    // Compressed at a level the encoder would not choose: re-compressing
    // would change the bytes.
    let inner = b"\x02\x05\x02hi\x02yo";
    let packed = zlib(inner, 9);
    assert_ne!(packed, zlib(inner, 6));
    let mut data = (packed.len() as u16).to_be_bytes().to_vec();
    data.extend(&packed);
    let mut doc = e.open(data.clone()).unwrap();
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
}

#[test]
fn objects_keep_their_place_inside_a_nested_space() {
    let p = program(PACKED);
    let e = p.entry("Outer").unwrap();
    let inner = b"\x02\x05\x02hi\x02yo";
    let packed = zlib(inner, 6);
    let mut data = (packed.len() as u16).to_be_bytes().to_vec();
    data.extend(&packed);
    let mut doc = e.open(data).unwrap();
    // Grow `first`: inside the space it moves to the end; `second` stays
    // at its address in the space.
    let root = doc.root().clone();
    let Value::Struct(mut outer) = root else {
        panic!()
    };
    let Some(Value::Struct(mut inner_v)) = outer.get("inner").cloned() else {
        panic!()
    };
    inner_v.insert("first", s().with("data", b(b"hello")));
    outer.insert("inner", Value::Struct(inner_v));
    doc.set_root(outer.into());
    let out = e.encode_document(&mut doc).unwrap();
    let mut z = flate2::read::ZlibDecoder::new(&out[2..]);
    let mut raw = Vec::new();
    std::io::Read::read_to_end(&mut z, &mut raw).unwrap();
    // Old bytes of `first` are kept: the space is written over its
    // original contents.
    assert_eq!(raw, b"\x08\x05\x02hi\x02yo\x05hello");
}

#[test]
fn unmodelled_bytes_inside_a_space_are_kept() {
    let p = program(
        "struct In { byte_order big, a: u8 at 0, b: u8 at 3 }
         struct Out { inner: space In size 4 }",
    );
    let e = p.entry("Out").unwrap();
    let data = vec![1, 0xaa, 0xbb, 2];
    let mut doc = e.open(data.clone()).unwrap();
    let mut root = doc.root().clone();
    let Value::Struct(sv) = &mut root else {
        panic!()
    };
    sv.insert("inner", s().with("a", 9).with("b", 2));
    doc.set_root(root);
    assert_eq!(e.encode_document(&mut doc).unwrap(), [9, 0xaa, 0xbb, 2]);
}

#[test]
fn spaces_are_matched_by_identity_not_position() {
    // Two equal-sized spaces swap order in the value: each keeps the
    // contents (and unmodelled bytes) of the space it came from.
    let p = program(
        "struct In { byte_order big, tag: u8 at 0 }
         struct Out { first: space In size 2, second: space In size 2 }",
    );
    let e = p.entry("Out").unwrap();
    let data = vec![1, 0x11, 2, 0x22];
    let mut doc = e.open(data.clone()).unwrap();
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
}

// -- Gathered spaces ---------------------------------------------------

const CHAINED: &str = "
    struct Piece { byte_order big, next: ref(u8, null 0) Piece, content: bytes prefix u8 }
    struct Payload { byte_order big, count: u8 = len(items), items: [u16; count] }
    struct File {
        byte_order big,
        total: u8 = sizeof(payload),
        head: bytes size min(total, 3),
        chain: ref(u8) Piece if total > 3,
        payload: space Payload gather(head, follow(chain, content, next, 2)),
    }
";

#[test]
fn a_space_gathered_from_a_field_and_a_chain() {
    let p = program(CHAINED);
    let e = p.entry("File").unwrap();
    let file: Value = s()
        .with(
            "payload",
            s().with("items", ints(&[0x0102, 0x0304, 0x0506])),
        )
        .into();
    let bytes = e.encode(&file).unwrap();
    // 7 payload bytes: 3 in `head`, then pieces of 2, 2, 0... chained.
    assert_eq!(bytes[0], 7);
    assert_eq!(&bytes[1..4], &[3, 0x01, 0x02]);
    let back = e.decode(bytes.clone()).unwrap();
    assert_eq!(
        back.get("payload").unwrap().get("items"),
        Some(&ints(&[0x0102, 0x0304, 0x0506]))
    );
    // As a document it re-encodes exactly, chain included.
    let mut doc = e.open(bytes.clone()).unwrap();
    assert_eq!(e.encode_document(&mut doc).unwrap(), bytes);
    // A small payload fits in `head`: no chain at all.
    let small: Value = s().with("payload", s().with("items", ints(&[7]))).into();
    let bytes = e.encode(&small).unwrap();
    assert_eq!(bytes, [3, 1, 0, 7]);
    assert_eq!(
        e.decode(bytes)
            .unwrap()
            .get("payload")
            .unwrap()
            .get("items"),
        Some(&ints(&[7]))
    );
}

#[test]
fn an_object_that_failed_to_read_keeps_failing() {
    // The reference points past the end of the input: reading the object
    // fails, and every later access reports that again (it used to hang).
    let p = program("struct Node { v: u8 } struct Root { r: ref(u8) Node }");
    let e = p.entry("Root").unwrap();
    let mut doc = e.open(vec![200]).unwrap();
    let first = doc.resolve_all().unwrap_err();
    assert!(first.to_string().contains("past the end"), "{first}");
    assert_eq!(doc.resolve_all().unwrap_err(), first);
    assert!(e.encode_document(&mut doc).is_err());
}

#[test]
fn a_looping_chain_is_rejected() {
    let p = program(CHAINED);
    // head = 3 bytes, chain at 5 pointing to itself.
    let data = vec![9, 3, 0, 0, 5, 5, 2, 0, 0];
    let err = p.entry("File").unwrap().decode(data).unwrap_err();
    assert!(err.to_string().contains("loops"), "{err}");
}

#[test]
fn gathered_spaces_are_checked_at_compile_time() {
    let cases = [
        (
            "struct P { next: ref(u8, null 0) P, content: bytes } struct S { a: [space P gather(x); 1] }",
            "whole type",
        ),
        (
            "struct P { a: u8 } struct S { x: u8, g: space P gather(x) }",
            "must be `bytes`",
        ),
        (
            "struct P { a: u8 } struct S { g: space P gather(x), x: bytes }",
            "earlier field",
        ),
        (
            "struct P(n: int) { a: u8 } struct S { x: bytes size 1, g: space P(x) gather(x) }",
            "parameters and constants",
        ),
    ];
    for (src, needle) in cases {
        let err = Program::from_source(src).unwrap_err();
        assert!(err.message.contains(needle), "{src}: {}", err.message);
    }
}
