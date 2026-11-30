//! Any bytes, read as each format in `formats/`: decoding, re-encoding,
//! and opening a document return a value or an error.

#![no_main]

use std::sync::LazyLock;

use binal_core::{Limits, Program, Value};
use libfuzzer_sys::fuzz_target;

struct Format {
    program: Program,
    root: &'static str,
    args: Vec<Value>,
}

macro_rules! format {
    ($schema:literal, $root:literal $(, $arg:expr)*) => {
        Format {
            program: Program::from_source(include_str!(concat!(
                "../../formats/", $schema, ".binal"
            )))
            .unwrap(),
            root: $root,
            args: vec![$(Value::Int($arg)),*],
        }
    };
}

static FORMATS: LazyLock<Vec<Format>> = LazyLock::new(|| {
    vec![
        format!("elf", "Elf"),
        format!("zip", "Zip"),
        format!("pcapng", "Pcapng"),
        format!("tiff", "Tiff"),
        format!("mp4", "Mp4"),
        format!("sqlite", "Table", 2, 1024, 1024),
        format!("sqlite", "Table", 3, 512, 512),
        format!("png", "Png"),
        format!("gif", "Gif"),
        format!("wav", "Wav"),
        format!("tar", "Tar"),
        format!("gzip", "Gzip"),
    ]
});

fuzz_target!(|data: &[u8]| {
    let limits = Limits {
        max_field_length: 1 << 20,
        max_collection_size: 10_000,
        max_input_size: 1 << 20,
        ..Limits::default()
    };
    for format in FORMATS.iter() {
        let entry = format
            .program
            .entry(format.root)
            .unwrap()
            .with_args(format.args.clone())
            .unwrap()
            .with_limits(limits);
        if let Ok((value, _)) = entry.decode_prefix(data.to_vec()) {
            let _ = entry.encode(&value);
        }
        let found = entry.inspect(data.to_vec());
        found.layout();
        found.explain();
        if let Ok(mut document) = entry.open(data.to_vec()) {
            let _ = document.resolve_all();
            // An unedited document encodes to the bytes it was read from.
            if let Ok(encoded) = entry.encode_document(&mut document) {
                assert_eq!(encoded, data);
            }
        }
    }
});
