//! Real formats: each schema in `formats/` decodes fixtures produced by
//! independent tools, matches the values independent readers report,
//! and re-encodes to the original bytes.
//!
//! Fixtures and expected values come from `formats/fixtures/generate.py`.

use std::path::PathBuf;

use binal_core::{ObjectId, Program, Value};
use serde_json::Value as Json;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formats")
}

fn schema(name: &str) -> Program {
    let path = root().join(format!("{name}.binal"));
    let src = std::fs::read_to_string(&path).unwrap();
    Program::from_source(&src).unwrap_or_else(|e| panic!("{}:\n{}", path.display(), e.render(&src)))
}

fn fixture(name: &str) -> (Vec<u8>, Json) {
    let dir = root().join("fixtures");
    let data = std::fs::read(dir.join(name)).unwrap();
    let expected =
        serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap())
            .unwrap();
    (data, expected)
}

fn int(v: &Value, path: &str) -> i128 {
    at(v, path)
        .as_int()
        .unwrap_or_else(|| panic!("{path} is {}", at(v, path)))
}

/// The value at a dotted path, with `[i]` indexing.
fn at<'a>(v: &'a Value, path: &str) -> &'a Value {
    let mut cur = v;
    for part in path.split('.') {
        let (name, index) = match part.split_once('[') {
            Some((n, i)) => (n, Some(i.trim_end_matches(']').parse::<usize>().unwrap())),
            None => (part, None),
        };
        if !name.is_empty() {
            cur = cur
                .get(name)
                .unwrap_or_else(|| panic!("no `{name}` in {path}"));
        }
        if let Some(i) = index {
            cur = &cur
                .as_array()
                .unwrap_or_else(|| panic!("{path}: not an array"))[i];
        }
    }
    cur
}

fn array<'a>(v: &'a Value, path: &str) -> &'a [Value] {
    at(v, path).as_array().unwrap()
}

fn str_of(v: &Value) -> String {
    match v {
        Value::Str(s) => s.to_string(),
        Value::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
        other => panic!("not text: {other}"),
    }
}

fn round_trips(program: &Program, ty: &str, data: &[u8], value: &Value) {
    let entry = program.entry(ty).unwrap();
    let encoded = entry
        .encode(value)
        .unwrap_or_else(|e| panic!("encode {ty}: {e}"));
    if encoded != data {
        let first = encoded
            .iter()
            .zip(data)
            .position(|(a, b)| a != b)
            .unwrap_or(encoded.len().min(data.len()));
        panic!(
            "{ty}: re-encoding differs at byte {first} (lengths {} vs {})",
            encoded.len(),
            data.len()
        );
    }
}

fn check_elf(file: &str) {
    let p = schema("elf");
    let (data, exp) = fixture(file);
    let elf = p
        .entry("Elf")
        .unwrap()
        .decode(data.clone())
        .unwrap_or_else(|e| panic!("{e}"));
    let class = if exp["class"] == "ELF64" {
        "elf64"
    } else {
        "elf32"
    };
    assert_eq!(at(&elf, "class").to_string(), class);
    let data_order = if exp["data"] == "little endian" {
        "little"
    } else {
        "big"
    };
    assert_eq!(at(&elf, "data").to_string(), data_order);
    assert_eq!(int(&elf, "entry"), exp["entry"].as_i64().unwrap() as i128);
    assert_eq!(
        int(&elf, "shstrndx"),
        exp["shstrndx"].as_i64().unwrap() as i128
    );
    let sections = array(&elf, "sections");
    let names = array(&elf, "names");
    let expected = exp["sections"].as_array().unwrap();
    assert_eq!(sections.len(), expected.len());
    for (i, e) in expected.iter().enumerate() {
        assert_eq!(
            str_of(at(&names[i], "value")),
            e["name"].as_str().unwrap(),
            "section {i} name"
        );
        assert_eq!(
            int(&sections[i], "offset"),
            e["offset"].as_i64().unwrap() as i128,
            "section {i} offset"
        );
        assert_eq!(
            int(&sections[i], "size"),
            e["size"].as_i64().unwrap() as i128,
            "section {i} size"
        );
    }
    let segments = array(&elf, "segments");
    let expected = exp["segments"].as_array().unwrap();
    assert_eq!(segments.len(), expected.len());
    for (s, e) in segments.iter().zip(expected) {
        assert_eq!(int(s, "offset"), e["offset"].as_i64().unwrap() as i128);
        assert_eq!(int(s, "filesz"), e["filesz"].as_i64().unwrap() as i128);
    }
    // Gaps between sections that no header describes are preserved by
    // encoding over the original; everything described re-encodes.
    let entry = p.entry("Elf").unwrap();
    assert_eq!(entry.encode_over(&data, &elf).unwrap(), data);
}

#[test]
fn elf64_little_endian() {
    check_elf("elf64le.bin");
}

#[test]
fn elf32_big_endian() {
    check_elf("elf32be.bin");
    let p = schema("elf");
    let (data, _) = fixture("elf32be.bin");
    let elf = p.entry("Elf").unwrap().decode(data.clone()).unwrap();
    // This file has no unmodelled bytes, so plain encoding reproduces it.
    round_trips(&p, "Elf", &data, &elf);
}

#[test]
fn zip() {
    let p = schema("zip");
    let (data, exp) = fixture("archive.zip");
    let zip = p
        .entry("Zip")
        .unwrap()
        .decode(data.clone())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        str_of(at(&zip, "end.comment")),
        exp["comment"].as_str().unwrap()
    );
    let directory = array(&zip, "directory");
    let expected = exp["files"].as_array().unwrap();
    assert_eq!(directory.len(), expected.len());
    for (entry, e) in directory.iter().zip(expected) {
        assert_eq!(str_of(at(entry, "name")), e["name"].as_str().unwrap());
        assert_eq!(int(entry, "method"), e["method"].as_i64().unwrap() as i128);
        assert_eq!(int(entry, "crc"), e["crc"].as_i64().unwrap() as i128);
        assert_eq!(
            int(entry, "compressed_size"),
            e["compressed_size"].as_i64().unwrap() as i128
        );
        assert_eq!(int(entry, "size"), e["size"].as_i64().unwrap() as i128);
        assert_eq!(str_of(at(entry, "file.name")), e["name"].as_str().unwrap());
    }
    // As a document, each local file is the object a directory entry
    // refers to, at the offset zipfile reports.
    let entry = p.entry("Zip").unwrap();
    let mut doc = entry.open(data.clone()).unwrap();
    doc.resolve_all().unwrap();
    let mut offsets: Vec<u64> = doc.objects().map(|(_, o)| o.address).collect();
    offsets.sort();
    let mut expected_offsets: Vec<u64> = expected
        .iter()
        .map(|e| e["offset"].as_u64().unwrap())
        .collect();
    expected_offsets.sort();
    assert_eq!(offsets, expected_offsets);
    // The archive is fully described: the document re-encodes exactly.
    assert_eq!(entry.encode_document(&mut doc).unwrap(), data);
    // A plain value re-encodes to a valid archive with the same files,
    // laid out by allocation.
    let rebuilt = entry.encode(&zip).unwrap();
    let again = entry.decode(rebuilt).unwrap();
    assert_eq!(at(&again, "directory"), at(&zip, "directory"));

    // A flipped byte inside deflated data fails its CRC check.
    let mut corrupt = data.clone();
    let start = (expected[0]["offset"].as_i64().unwrap() + 30 + "readme.txt".len() as i64) as usize;
    corrupt[start + 3] ^= 0x40;
    let err = p.entry("Zip").unwrap().decode(corrupt).unwrap_err();
    assert!(err.path.contains("data"), "{err}");
}

#[test]
fn pcapng() {
    let p = schema("pcapng");
    let (data, exp) = fixture("capture.pcapng");
    let file = p
        .entry("Pcapng")
        .unwrap()
        .decode(data.clone())
        .unwrap_or_else(|e| panic!("{e}"));
    let blocks = array(&file, "section.blocks");
    let interface = blocks.iter().find(|b| int(b, "type") == 1).unwrap();
    assert_eq!(
        int(interface, "body.link_type"),
        exp["linktype"].as_i64().unwrap() as i128
    );
    assert_eq!(
        int(interface, "body.snap_length"),
        exp["snaplen"].as_i64().unwrap() as i128
    );
    let packets: Vec<&Value> = blocks.iter().filter(|b| int(b, "type") == 6).collect();
    let expected = exp["packets"].as_array().unwrap();
    assert_eq!(packets.len(), expected.len());
    for (packet, e) in packets.iter().zip(expected) {
        let micros = (int(packet, "body.timestamp_high") << 32) | int(packet, "body.timestamp_low");
        assert_eq!(micros as f64 / 1e6, e["ts"].as_f64().unwrap());
        let hex: String = at(packet, "body.data")
            .as_bytes()
            .unwrap()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, e["data"].as_str().unwrap());
    }
    round_trips(&p, "Pcapng", &data, &file);
}

#[test]
fn tiff() {
    let p = schema("tiff");
    let (data, exp) = fixture("image.tiff");
    let tiff = p
        .entry("Tiff")
        .unwrap()
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    let entries = array(&tiff, "ifd.entries");
    let counts = exp["tag_counts"].as_object().unwrap();
    assert_eq!(entries.len(), counts.len());
    for entry in entries {
        let tag = int(entry, "tag").to_string();
        let expected = counts
            .get(&tag)
            .unwrap_or_else(|| panic!("unexpected tag {tag}"));
        // An ASCII value is one string to Pillow and `count` bytes to TIFF.
        if int(entry, "type") != 2 {
            assert_eq!(
                int(entry, "count"),
                expected.as_i64().unwrap() as i128,
                "tag {tag}"
            );
        }
    }
    let width = entries.iter().find(|e| int(e, "tag") == 256).unwrap();
    let inline = at(width, "inline").as_bytes().unwrap();
    assert_eq!(
        u16::from_le_bytes([inline[0], inline[1]]) as i64,
        exp["width"].as_i64().unwrap()
    );
    let description = entries.iter().find(|e| int(e, "tag") == 270).unwrap();
    assert_eq!(
        str_of(at(description, "data")),
        format!("{}\0", exp["description"].as_str().unwrap())
    );
    assert!(at(&tiff, "ifd.next").is_none());
    // Pixel strips are not modelled: encoding the document over the
    // file keeps them, and every object goes back where it was.
    let entry = p.entry("Tiff").unwrap();
    let mut doc = entry.open(data.clone()).unwrap();
    assert_eq!(entry.encode_document(&mut doc).unwrap(), data);
}

fn child<'a>(boxes: &'a [Value], kind: &[u8]) -> &'a Value {
    boxes
        .iter()
        .find(|b| at(b, "type").as_bytes() == Some(kind))
        .unwrap_or_else(|| panic!("no {} box", String::from_utf8_lossy(kind)))
}

#[test]
fn mp4() {
    let p = schema("mp4");
    let (data, exp) = fixture("clip.mp4");
    let mp4 = p
        .entry("Mp4")
        .unwrap()
        .decode(data.clone())
        .unwrap_or_else(|e| panic!("{e}"));
    let top = array(&mp4, "boxes");
    let moov = array(child(top, b"moov"), "body.boxes");
    let mvhd = at(child(moov, b"mvhd"), "body");
    let duration = int(mvhd, "duration") as f64 / int(mvhd, "timescale") as f64;
    assert!(
        (duration - exp["duration"].as_f64().unwrap()).abs() < 0.05,
        "{duration}"
    );
    let traks: Vec<&Value> = moov
        .iter()
        .filter(|b| at(b, "type").as_bytes() == Some(b"trak"))
        .collect();
    let streams = exp["streams"].as_array().unwrap();
    assert_eq!(traks.len(), streams.len());
    for (trak, stream) in traks.iter().zip(streams) {
        let mdia = array(child(array(trak, "body.boxes"), b"mdia"), "body.boxes");
        let mdhd = at(child(mdia, b"mdhd"), "body");
        assert_eq!(
            format!("1/{}", int(mdhd, "timescale")),
            stream["time_base"].as_str().unwrap()
        );
        // ffprobe reports the media duration less the edit list's
        // initial skip (AAC encoder priming).
        let skip = array(trak, "body.boxes")
            .iter()
            .find(|b| at(b, "type").as_bytes() == Some(b"edts"))
            .map_or(0, |edts| {
                int(
                    at(child(array(edts, "body.boxes"), b"elst"), "body"),
                    "entries[0].media_time",
                )
            });
        assert_eq!(
            int(mdhd, "duration") - skip,
            stream["duration_ts"].as_i64().unwrap() as i128
        );
        let handler = at(child(mdia, b"hdlr"), "body.handler_type")
            .as_bytes()
            .unwrap();
        let kind = match handler {
            b"vide" => "video",
            b"soun" => "audio",
            other => panic!("handler {other:?}"),
        };
        assert_eq!(kind, stream["codec_type"].as_str().unwrap());
        let stbl = array(
            child(array(child(mdia, b"minf"), "body.boxes"), b"stbl"),
            "body.boxes",
        );
        assert_eq!(
            int(at(child(stbl, b"stsz"), "body"), "sample_count"),
            stream["nb_frames"].as_i64().unwrap() as i128
        );
    }
    round_trips(&p, "Mp4", &data, &mp4);
}

/// Leaf cells of a table b-tree, in key order.
fn leaf_cells<'a>(page: &'a Value, out: &mut Vec<&'a Value>) {
    for cell in array(page, "cells") {
        match cell.get("child") {
            Some(child) => leaf_cells(child, out),
            None => out.push(cell),
        }
    }
    if let Some(right) = page.get("right").filter(|r| !r.is_none()) {
        leaf_cells(right, out);
    }
}

/// A column as sqlite3 reports it, given its serial type.
fn column(value: &Value, serial_type: i128) -> Json {
    match serial_type {
        0 => Json::Null,
        8 => Json::from(0),
        9 => Json::from(1),
        1..=6 => Json::from(value.as_int().unwrap() as i64),
        7 => match value {
            Value::Float(f) => Json::from(*f),
            other => panic!("{other}"),
        },
        t if t % 2 == 0 => Json::from(
            value
                .as_bytes()
                .unwrap()
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect::<String>(),
        ),
        _ => Json::from(value.as_str().unwrap()),
    }
}

fn row(cell: &Value) -> (i128, Vec<Json>) {
    let types = array(cell, "record.serial_types");
    let values = array(cell, "record.values");
    (
        int(cell, "rowid"),
        values
            .iter()
            .zip(types)
            .map(|(v, t)| column(v, t.as_int().unwrap()))
            .collect(),
    )
}

#[test]
fn sqlite() {
    let p = schema("sqlite");
    let (data, exp) = fixture("database.sqlite");
    let db = p
        .entry("Database")
        .unwrap()
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    let page_size = int(&db, "header.page_size");
    assert_eq!(page_size, exp["page_size"].as_i64().unwrap() as i128);
    assert_eq!(
        int(&db, "header.page_count"),
        exp["page_count"].as_i64().unwrap() as i128
    );

    let mut schema_cells = Vec::new();
    leaf_cells(at(&db, "schema"), &mut schema_cells);
    let schema_rows: Vec<Vec<Json>> = schema_cells.iter().map(|c| row(c).1).collect();
    assert_eq!(Json::from(schema_rows.clone()), exp["schema"]);

    // Decode the table through its root page, found in the schema.
    let root = schema_rows[0][3].as_i64().unwrap() as i128;
    let table = p
        .entry("Table")
        .unwrap()
        .with_args(vec![
            Value::Int(root),
            Value::Int(page_size),
            Value::Int(page_size),
        ])
        .unwrap();
    let tree = table
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    assert_eq!(
        int(&tree, "root_page.type"),
        5,
        "the fixture's table spans several pages"
    );
    let mut cells = Vec::new();
    leaf_cells(at(&tree, "root_page"), &mut cells);
    let expected = exp["rows"].as_array().unwrap();
    assert_eq!(cells.len(), expected.len());
    for (cell, e) in cells.iter().zip(expected) {
        let (rowid, mut values) = row(cell);
        // `id INTEGER PRIMARY KEY` is the rowid; the record stores NULL.
        values[0] = Json::from(rowid as i64);
        // A REAL column may store a whole number as an integer.
        if let Some(i) = values[2].as_i64() {
            values[2] = Json::from(i as f64);
        }
        assert_eq!(&Json::from(values), e, "row {rowid}");
    }
    // Free space inside pages is not modelled: encoding the documents
    // over the file keeps it, and every page and cell goes back in place.
    let mut doc = table.open(data.clone()).unwrap();
    assert_eq!(table.encode_document(&mut doc).unwrap(), data);
    let database = p.entry("Database").unwrap();
    let mut doc = database.open(data.clone()).unwrap();
    assert_eq!(database.encode_document(&mut doc).unwrap(), data);
}

#[test]
fn sqlite_overflow_pages() {
    let p = schema("sqlite");
    let (data, exp) = fixture("overflow.sqlite");
    let db = p
        .entry("Database")
        .unwrap()
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    let mut schema_cells = Vec::new();
    leaf_cells(at(&db, "schema"), &mut schema_cells);
    let root = row(schema_cells[0]).1[3].as_i64().unwrap() as i128;
    let table = p
        .entry("Table")
        .unwrap()
        .with_args(vec![Value::Int(root), Value::Int(512), Value::Int(512)])
        .unwrap();
    let tree = table
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    let mut cells = Vec::new();
    leaf_cells(at(&tree, "root_page"), &mut cells);
    let expected = exp["rows"].as_array().unwrap();
    assert_eq!(cells.len(), expected.len());
    for (cell, e) in cells.iter().zip(expected) {
        let (rowid, mut values) = row(cell);
        values[0] = Json::from(rowid as i64);
        assert_eq!(&Json::from(values), e, "row {rowid}");
    }
    assert!(
        cells
            .iter()
            .filter(|c| !at(c, "overflow").is_none())
            .count()
            >= 6,
        "most rows overflow"
    );
    // Unchanged, the document re-encodes to the same file: every chain
    // keeps its pages.
    let mut doc = table.open(data.clone()).unwrap();
    assert_eq!(table.encode_document(&mut doc).unwrap(), data);
}

#[test]
fn sqlite_index() {
    let p = schema("sqlite");
    let (data, exp) = fixture("index.sqlite");
    let db = p
        .entry("Database")
        .unwrap()
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    let mut schema_cells = Vec::new();
    leaf_cells(at(&db, "schema"), &mut schema_cells);
    let schema_rows: Vec<Vec<Json>> = schema_cells.iter().map(|c| row(c).1).collect();
    assert_eq!(Json::from(schema_rows.clone()), exp["schema"]);
    let root = schema_rows.iter().find(|r| r[0] == "index").unwrap()[3]
        .as_i64()
        .unwrap() as i128;
    let index = p
        .entry("Table")
        .unwrap()
        .with_args(vec![Value::Int(root), Value::Int(512), Value::Int(512)])
        .unwrap();
    let tree = index
        .decode_prefix(data.clone())
        .unwrap_or_else(|e| panic!("{e}"))
        .0;
    assert_eq!(
        int(&tree, "root_page.type"),
        2,
        "the fixture's index spans several pages"
    );
    // An interior index cell holds a key too: entries come in order from
    // the left subtree, the cell itself, then the next subtree.
    fn entries<'a>(page: &'a Value, out: &mut Vec<&'a Value>) {
        for cell in array(page, "cells") {
            if let Some(child) = cell.get("child") {
                entries(child, out);
            }
            out.push(cell);
        }
        if let Some(right) = page.get("right").filter(|r| !r.is_none()) {
            entries(right, out);
        }
    }
    let mut cells = Vec::new();
    entries(at(&tree, "root_page"), &mut cells);
    let keys: Vec<Json> = cells
        .iter()
        .map(|c| {
            let types = array(c, "record.serial_types");
            let values = array(c, "record.values");
            Json::from(
                values
                    .iter()
                    .zip(types)
                    .map(|(v, t)| column(v, t.as_int().unwrap()))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    assert_eq!(Json::from(keys), exp["entries"]);
    assert!(
        cells.iter().any(|c| !at(c, "overflow").is_none()),
        "some keys overflow"
    );
    let mut doc = index.open(data.clone()).unwrap();
    assert_eq!(index.encode_document(&mut doc).unwrap(), data);
}

/// Growing a row rebuilds its overflow chain: the edited document
/// decodes to the new row and leaves the others intact. (The result is
/// not yet a database SQLite accepts: SQLite's own allocator invariants
/// -- the page count, the free-page list, per-page fragmentation -- are
/// not modelled, so new pages are appended and old ones are not freed.)
#[test]
fn sqlite_overflow_chains_are_rebuilt_when_a_row_grows() {
    let p = schema("sqlite");
    let (data, _) = fixture("overflow.sqlite");
    // The table's root page, from the schema.
    let table = p
        .entry("Table")
        .unwrap()
        .with_args(vec![Value::Int(2), Value::Int(512), Value::Int(512)])
        .unwrap();
    let mut doc = table.open(data.clone()).unwrap();
    doc.resolve_all().unwrap();
    // Find the leaf cell of row 3 and give it a longer body.
    let long = "grown ".repeat(700);
    let mut edited = None;
    let ids: Vec<ObjectId> = doc.objects().map(|(id, _)| id).collect();
    for id in ids {
        let o = doc.object(id).unwrap();
        if o.value.get("rowid") == Some(&Value::Int(3)) {
            let mut cell = o.value.clone();
            let Value::Struct(c) = &mut cell else {
                panic!()
            };
            let Some(Value::Struct(mut record)) = c.get("record").cloned() else {
                panic!()
            };
            let mut values = record
                .get("values")
                .and_then(Value::as_array)
                .unwrap()
                .to_vec();
            values[1] = Value::str(long.as_str());
            record.insert("values", Value::from(values));
            let mut types = record
                .get("serial_types")
                .and_then(Value::as_array)
                .unwrap()
                .to_vec();
            types[1] = Value::Int(long.len() as i128 * 2 + 13);
            record.insert("serial_types", Value::from(types));
            c.insert("record", Value::Struct(record));
            edited = Some((id, cell));
            break;
        }
    }
    let (id, cell) = edited.expect("row 3 is a leaf cell");
    doc.set_object(id, cell).unwrap();
    let out = table.encode_document(&mut doc).unwrap();
    let tree = table.decode_prefix(out).unwrap_or_else(|e| panic!("{e}")).0;
    let mut cells = Vec::new();
    leaf_cells(at(&tree, "root_page"), &mut cells);
    let body = |rowid: i128| -> Json {
        row(cells.iter().find(|c| int(c, "rowid") == rowid).unwrap()).1[1].clone()
    };
    assert_eq!(body(3), Json::from(long));
    assert!(body(4).as_str().unwrap().starts_with("<4>"));
}

fn decode(p: &Program, ty: &str, data: &[u8]) -> Value {
    p.entry(ty)
        .unwrap()
        .decode(data.to_vec())
        .unwrap_or_else(|e| panic!("{ty}: {e}"))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn png() {
    let p = schema("png");
    let (data, exp) = fixture("image.png");
    let png = decode(&p, "Png", &data);
    let chunks = array(&png, "chunks");
    assert_eq!(str_of(at(&chunks[0], "type")), "IHDR");
    assert_eq!(
        int(&chunks[0], "data.width"),
        exp["width"].as_i64().unwrap() as i128
    );
    assert_eq!(
        int(&chunks[0], "data.height"),
        exp["height"].as_i64().unwrap() as i128
    );
    assert_eq!(exp["mode"], "RGB");
    assert_eq!(int(&chunks[0], "data.color_type"), 2);
    assert_eq!(int(&chunks[0], "data.bit_depth"), 8);
    let text: serde_json::Map<String, Json> = chunks
        .iter()
        .filter(|c| str_of(at(c, "type")) == "tEXt")
        .map(|c| {
            (
                str_of(at(c, "data.keyword")),
                Json::from(str_of(at(c, "data.text"))),
            )
        })
        .collect();
    assert_eq!(Json::from(text), exp["text"]);
    assert_eq!(str_of(at(chunks.last().unwrap(), "type")), "IEND");
    round_trips(&p, "Png", &data, &png);

    // A flipped bit in the image data breaks its chunk's CRC.
    let mut bad = data.clone();
    let idat = data.windows(4).position(|w| w == b"IDAT").unwrap();
    bad[idat + 6] ^= 1;
    assert!(p.entry("Png").unwrap().decode(bad).is_err());
}

#[test]
fn gif() {
    let p = schema("gif");
    let (data, exp) = fixture("animation.gif");
    let gif = decode(&p, "Gif", &data);
    assert_eq!(int(&gif, "width"), exp["width"].as_i64().unwrap() as i128);
    assert_eq!(int(&gif, "height"), exp["height"].as_i64().unwrap() as i128);
    let blocks = array(&gif, "blocks");
    let images = blocks
        .iter()
        .filter(|b| int(b, "introducer") == 0x2c)
        .count();
    assert_eq!(images as u64, exp["frames"].as_u64().unwrap());
    // Each frame's delay, in hundredths of a second, is in its graphic
    // control extension.
    let durations: Vec<i64> = blocks
        .iter()
        .filter(|b| int(b, "introducer") == 0x21 && int(b, "extension.label") == 0xf9)
        .map(|b| {
            let d = at(b, "extension.data[0].data").as_bytes().unwrap();
            i64::from(u16::from_le_bytes([d[1], d[2]])) * 10
        })
        .collect();
    assert_eq!(Json::from(durations), exp["durations"]);
    // The NETSCAPE2.0 application extension holds the loop count.
    let app = blocks
        .iter()
        .find(|b| int(b, "introducer") == 0x21 && int(b, "extension.label") == 0xff)
        .unwrap();
    assert_eq!(str_of(at(app, "extension.data[0].data")), "NETSCAPE2.0");
    let loop_count = at(app, "extension.data[1].data").as_bytes().unwrap();
    assert_eq!(
        i64::from(u16::from_le_bytes([loop_count[1], loop_count[2]])),
        exp["loop"].as_i64().unwrap()
    );
    assert_eq!(int(blocks.last().unwrap(), "introducer"), 0x3b);
    round_trips(&p, "Gif", &data, &gif);
}

#[test]
fn wav() {
    let p = schema("wav");
    let (data, exp) = fixture("audio.wav");
    let wav = decode(&p, "Wav", &data);
    let chunks = array(&wav, "chunks");
    let fmt = chunks
        .iter()
        .find(|c| str_of(at(c, "id")) == "fmt ")
        .unwrap();
    assert_eq!(
        int(fmt, "body.channels"),
        exp["channels"].as_i64().unwrap() as i128
    );
    assert_eq!(
        int(fmt, "body.sample_rate"),
        exp["sample_rate"].as_i64().unwrap() as i128
    );
    assert_eq!(
        int(fmt, "body.bits_per_sample"),
        exp["sample_width"].as_i64().unwrap() as i128 * 8
    );
    let samples = at(
        chunks
            .iter()
            .find(|c| str_of(at(c, "id")) == "data")
            .unwrap(),
        "body",
    )
    .as_bytes()
    .unwrap();
    assert_eq!(hex(samples), exp["samples"]);
    assert_eq!(
        samples.len() as i128 / int(fmt, "body.block_align"),
        exp["frames"].as_i64().unwrap() as i128
    );
    round_trips(&p, "Wav", &data, &wav);
}

#[test]
fn tar() {
    let p = schema("tar");
    let (data, exp) = fixture("archive.tar");
    let tar = decode(&p, "Tar", &data);
    let members = array(&tar, "members");
    let expected = exp["members"].as_array().unwrap();
    // The last member is the first zero block, which ends the archive.
    assert_eq!(members.len(), expected.len() + 1);
    assert_eq!(str_of(at(members.last().unwrap(), "name")), "");
    let octal = |m: &Value, field: &str| {
        let text = str_of(at(m, field));
        i64::from_str_radix(text.trim_matches(|c| c == '\0' || c == ' '), 8).unwrap()
    };
    for (m, e) in members.iter().zip(expected) {
        let name = str_of(at(m, "name"));
        assert_eq!(name.trim_end_matches('/'), e["name"]);
        assert_eq!(int(m, "kind") == i128::from(b'5'), e["directory"] == true);
        assert_eq!(octal(m, "mode"), e["mode"].as_i64().unwrap());
        assert_eq!(octal(m, "mtime"), e["mtime"].as_i64().unwrap());
        assert_eq!(str_of(at(m, "user")), e["user"]);
        let content = at(m, "data").as_bytes().unwrap();
        assert_eq!(content.len() as u64, e["size"].as_u64().unwrap());
        assert_eq!(hex(content), e["content"]);
    }
    round_trips(&p, "Tar", &data, &tar);
}

#[test]
fn gzip() {
    let p = schema("gzip");
    let (data, exp) = fixture("notes.txt.gz");
    let gz = decode(&p, "Gzip", &data);
    assert_eq!(int(&gz, "mtime"), exp["mtime"].as_i64().unwrap() as i128);
    assert_eq!(str_of(at(&gz, "name")), "notes.txt");
    let mut content = String::new();
    std::io::Read::read_to_string(
        &mut flate2::read::DeflateDecoder::new(at(&gz, "data").as_bytes().unwrap()),
        &mut content,
    )
    .unwrap();
    assert_eq!(content, exp["content"].as_str().unwrap());
    round_trips(&p, "Gzip", &data, &gz);

    // A wrong trailer CRC is rejected.
    let mut bad = data.clone();
    let crc = data.len() - 8;
    bad[crc] ^= 1;
    assert!(p.entry("Gzip").unwrap().decode(bad).is_err());
}
