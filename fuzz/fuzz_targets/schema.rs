//! Any schema text, and any bytes after a zero byte, read as each type
//! the schema defines.

#![no_main]

use binal_core::{Limits, Program};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: &[u8]| {
    let split = input.iter().position(|&b| b == 0).unwrap_or(input.len());
    let Ok(source) = std::str::from_utf8(&input[..split]) else {
        return;
    };
    let data = input.get(split + 1..).unwrap_or_default();
    let program = match Program::from_source(source) {
        Ok(program) => program,
        Err(e) => {
            // Rendering points into the source, so it must not panic.
            e.render(source);
            return;
        }
    };
    let limits = Limits {
        max_field_length: 1 << 16,
        max_collection_size: 1000,
        max_input_size: 1 << 16,
        ..Limits::default()
    };
    for name in program.type_names() {
        let Ok(entry) = program.entry(name) else {
            continue;
        };
        let entry = entry.with_limits(limits);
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
