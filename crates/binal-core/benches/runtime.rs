//! Runtime throughput: decode and encode of small records (the Python
//! benchmark's scenarios, without the binding) and of real formats.
//!
//! Run with `cargo bench -p binal-core`; profile with
//! `cargo bench -p binal-core --profile profiling`.

use std::hint::black_box;
use std::path::PathBuf;

use binal_core::{Program, Value};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};

const RECORDS: &str = r#"
struct Packet {
    byte_order big,
    version: u8,
    payload: bytes prefix u16,
}

struct Flat {
    byte_order little,
    a: u8,
    b: u16,
    c: u32,
    d: i64,
    e: i16,
    f: f32,
    g: u8,
}

struct Point {
    byte_order big,
    x: i16,
    y: i16,
}

struct Points {
    byte_order big,
    count: u8 = len(points),
    points: [Point; count],
}

struct Samples {
    byte_order little,
    values: [u16; prefix u16],
}
"#;

fn record(c: &mut Criterion, program: &Program, name: &str, data: Vec<u8>) {
    let entry = program.entry(name).unwrap();
    let data = bytes::Bytes::from(data);
    let value = entry.decode(data.clone()).unwrap();
    assert_eq!(entry.encode(&value).unwrap(), data);
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Bytes(data.len() as u64));
    group.bench_function("decode", |b| {
        b.iter(|| entry.decode(black_box(data.clone())).unwrap())
    });
    group.bench_function("encode", |b| {
        b.iter(|| entry.encode(black_box(&value)).unwrap())
    });
    group.finish();
}

fn records(c: &mut Criterion) {
    let program = Program::from_source(RECORDS).unwrap();
    let mut packet = vec![1, 0, 100];
    packet.extend(b"Hello".repeat(20));
    record(c, &program, "Packet", packet);
    let mut flat = vec![1, 2, 0, 3, 0, 0, 0];
    flat.extend((-4i64).to_le_bytes());
    flat.extend((-5i16).to_le_bytes());
    flat.extend(0.5f32.to_le_bytes());
    flat.push(50);
    record(c, &program, "Flat", flat);
    let mut points = vec![16];
    for i in 0..16i16 {
        points.extend(i.to_be_bytes());
        points.extend((-i).to_be_bytes());
    }
    record(c, &program, "Points", points);
    let mut samples = 256u16.to_le_bytes().to_vec();
    for i in 0..256u16 {
        samples.extend(i.to_le_bytes());
    }
    record(c, &program, "Samples", samples);
}

fn formats_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formats")
}

fn format(c: &mut Criterion, schema: &str, root: &str, args: Vec<Value>, fixture: &str) {
    let source = std::fs::read_to_string(formats_dir().join(format!("{schema}.binal"))).unwrap();
    let program = Program::from_source(&source).unwrap();
    let entry = program.entry(root).unwrap().with_args(args).unwrap();
    let data =
        bytes::Bytes::from(std::fs::read(formats_dir().join("fixtures").join(fixture)).unwrap());
    let mut group = c.benchmark_group(format!("{schema}/{root}"));
    group.throughput(Throughput::Bytes(data.len() as u64));
    group.bench_function("decode", |b| {
        b.iter(|| entry.decode_prefix(black_box(data.clone())).unwrap())
    });
    group.bench_function("document", |b| {
        b.iter(|| {
            let mut document = entry.open(black_box(data.clone())).unwrap();
            document.resolve_all().unwrap();
            document
        })
    });
    let value = entry.decode_prefix(data.clone()).unwrap().0;
    if entry.encode(&value).is_ok() {
        group.bench_function("encode", |b| {
            b.iter(|| entry.encode(black_box(&value)).unwrap())
        });
    }
    group.finish();
}

fn formats(c: &mut Criterion) {
    format(c, "elf", "Elf", vec![], "elf64le.bin");
    format(c, "zip", "Zip", vec![], "archive.zip");
    format(c, "pcapng", "Pcapng", vec![], "capture.pcapng");
    format(c, "tiff", "Tiff", vec![], "image.tiff");
    format(c, "mp4", "Mp4", vec![], "clip.mp4");
    // The item table of the SQLite fixture: 300 rows over several pages.
    format(
        c,
        "sqlite",
        "Table",
        vec![Value::Int(2), Value::Int(1024), Value::Int(1024)],
        "database.sqlite",
    );
}

criterion_group!(benches, records, formats);
criterion_main!(benches);
