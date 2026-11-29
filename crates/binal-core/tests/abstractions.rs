//! High-level structures built from the core: address spaces and
//! references, composed with structs, arrays, frames, and `match`.

use binal_core::{ErrorKind, ObjectId, Program, StructValue, Value};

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
    let list = s().with("value", 1).with("next", s().with("value", 2).with("next", s().with("value", 3).with("next", Value::None)));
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
    let (Some(Value::Ref(a)), Some(Value::Ref(b))) = (doc.root().get("a").cloned(), doc.root().get("b").cloned()) else { panic!() };
    assert!(doc.same(a, b).unwrap());
    assert_eq!(doc.object(a).unwrap().value.get("v"), Some(&Value::Int(0x1234)));
    // Re-encoding the document keeps one copy, where it was.
    assert_eq!(e.encode_document(&mut doc).unwrap(), data);
    // Equal inline objects are stored once too.
    let leaf = s().with("v", 0x1234);
    assert_eq!(e.encode(&s().with("a", leaf.clone()).with("b", leaf).into()).unwrap(), data);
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
    assert_eq!(doc.objects().count(), 2, "objects 2 and 3; the root is not an object");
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
    let data = vec![3, 7, 11, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i', b'j', b'k', b'l'];
    let mut doc = e.open(data).unwrap();
    assert_eq!(doc.objects().count(), 0, "nothing beyond the index is read");
    assert_eq!(doc.object(ObjectId(2)).unwrap().value.get("data"), Some(&b(b"ijkl")));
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
    // bytes are not part of any value, so a fresh encoding zeroes them.
    let mut root = doc.root().clone();
    let Value::Struct(sv) = &mut root else { panic!() };
    sv.insert("a", s().with("s", "hello"));
    doc.set_root(root);
    let out = e.encode_document(&mut doc).unwrap();
    assert_eq!(out, b"\x08\x05\x00\x00\x00\x02yo\x05hello");
    assert_eq!(e.decode(out).unwrap().get("a").unwrap().get("s"), Some(&Value::Str("hello".into())));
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
    let chain = s().with("first", s().with("value", 7).with("next", s().with("value", 9).with("next", Value::None)));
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
    let v: Value = s().with("payload", s().with("items", ints(&[1, 2, 3, 0xdeadbeef])).with("name", "zipped".repeat(20))).into();
    let bytes = e.encode(&v).unwrap();
    assert!(bytes.len() < 4 + 2 + 16 + 120, "the payload is compressed");
    let mut z = flate2::read::ZlibDecoder::new(&bytes[4..]);
    let mut raw = Vec::new();
    std::io::Read::read_to_end(&mut z, &mut raw).unwrap();
    assert_eq!(&raw[..2], &[0, 4]);
    let back = e.decode(bytes).unwrap();
    assert_eq!(back.get("payload").unwrap().get("items"), Some(&ints(&[1, 2, 3, 0xdeadbeef])));
}

#[test]
fn a_space_must_be_covered_by_its_value() {
    let p = program("struct In { a: u8 } struct Out { inner: space In size 2 }");
    let err = p.entry("Out").unwrap().decode(vec![1, 2]).unwrap_err();
    assert!(matches!(err.kind, ErrorKind::RegionMismatch { expected: 2, actual: 1 }), "{err}");
}

// -- String tables: references allocated into a space ---------------------

const TABLE: &str = r#"
    type Name = str terminated 0
    struct Symbol(strings: space) { byte_order big, name: ref(u16, in strings) Name, value: u32 }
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
    let table: Value = s().with("symbols", Value::Array(vec![sym("main", 1), sym("exit", 2), sym("main", 3)])).into();
    let bytes = e.encode(&table).unwrap();
    // Three symbols, two distinct names: the table holds each name once.
    let strings = &bytes[2 + 3 * 6 + 2..];
    assert_eq!(strings, b"main\0exit\0");
    let back = e.decode(bytes.clone()).unwrap();
    let names: Vec<_> = back.get("symbols").unwrap().as_array().unwrap().iter().map(|s| s.get("name").unwrap().clone()).collect();
    assert_eq!(names, [Value::from("main"), Value::from("exit"), Value::from("main")]);
    // The table re-encodes exactly as a document, and rebuilds compactly
    // when its contents are left to the encoder.
    let mut doc = e.open(bytes.clone()).unwrap();
    assert_eq!(e.encode_document(&mut doc).unwrap(), bytes);
    let mut rebuilt = back.clone();
    let Value::Struct(sv) = &mut rebuilt else { panic!() };
    sv.insert("strings", Value::None);
    assert_eq!(e.encode(&rebuilt).unwrap(), bytes);
}

#[test]
fn references_into_a_space_must_precede_it() {
    let p = program(
        "type Name = str terminated 0
         struct Bad { byte_order big, n: u16 = sizeof(strings), strings: space bytes size n, name: ref(u16, in strings) Name }",
    );
    let err = p.entry("Bad").unwrap().encode(&s().with("name", "ab").into()).unwrap_err();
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
    let chunk = |tag: &[u8], body: Value| -> Value { s().with("tag", b(tag)).with("body", body).into() };
    let file: Value = s()
        .with(
            "chunks",
            Value::Array(vec![
                chunk(b"NUMS", ints(&[1, 2])),
                chunk(b"LIST", s().with("kind", b(b"info")).with("chunks", Value::Array(vec![chunk(b"NAME", b(b"abc"))])).into()),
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
    let p = program("struct Reg { byte_order big, raw: bytes size 4 at 0, word: u32 at 0, halves: [u16; 2] at 0 }");
    let e = p.entry("Reg").unwrap();
    let v = e.decode(vec![0, 1, 0, 2]).unwrap();
    assert_eq!(v.get("word"), Some(&Value::Int(0x0001_0002)));
    assert_eq!(v.get("halves"), Some(&ints(&[1, 2])));
    assert_eq!(e.encode(&v).unwrap(), [0, 1, 0, 2]);
    // Views that disagree cannot be written.
    let mut bad = v.clone();
    let Value::Struct(sv) = &mut bad else { panic!() };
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
    let rec = |id: i128, data: &[u8]| -> Value { s().with("id", id).with("payload", b(data)).into() };
    let archive: Value = s().with("directory", Value::Array(vec![rec(1, b"x"), rec(2, b"yz")])).into();
    let bytes = e.encode(&archive).unwrap();
    assert_eq!(bytes, b"\x02\x00\x00\x00\x09\x00\x00\x00\x0d\x00\x01\x01x\x00\x02\x02yz");
    assert_eq!(e.decode(bytes).unwrap().get("directory"), archive.get("directory"));
}
