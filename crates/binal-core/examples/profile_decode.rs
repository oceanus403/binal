//! A decode loop for profilers:
//! `cargo build -p binal-core --profile profiling --example profile_decode`
//! then e.g. `valgrind --tool=callgrind target/profiling/examples/profile_decode samples`.

use binal_core::Program;

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "samples".into());
    let (source, root, data): (&str, &str, Vec<u8>) = match which.as_str() {
        "flat" => (
            "struct Flat { byte_order little, a: u8, b: u16, c: u32, d: i64, e: i16, f: f32, g: u8 }",
            "Flat",
            vec![0; 22],
        ),
        _ => {
            let mut data = 256u16.to_le_bytes().to_vec();
            data.extend((0..256u16).flat_map(u16::to_le_bytes));
            (
                "struct Samples { byte_order little, values: [u16; prefix u16] }",
                "Samples",
                data,
            )
        }
    };
    let program = Program::from_source(source).unwrap();
    let entry = program.entry(root).unwrap();
    let data = bytes::Bytes::from(data);
    let encode = std::env::args().nth(2).as_deref() == Some("encode");
    let value = entry.decode(data.clone()).unwrap();
    for _ in 0..20_000 {
        if encode {
            std::hint::black_box(entry.encode(&value).unwrap());
        } else {
            std::hint::black_box(entry.decode(data.clone()).unwrap());
        }
    }
}
