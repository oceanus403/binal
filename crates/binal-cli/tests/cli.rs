//! The `binal` command, run as a user runs it.

use std::path::PathBuf;
use std::process::Command;

fn binal(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_binal"))
        .args(args)
        .output()
        .expect("binal runs");
    (
        out.status.success(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

fn formats() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formats")
}

fn temp_schema(name: &str, text: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("binal-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn check_lists_types_and_portability() {
    let elf = formats().join("elf.binal");
    let (ok, out, err) = binal(&["check", elf.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert!(out.lines().any(|l| l.starts_with("Elf")), "{out}");
    assert_eq!(out.lines().last(), Some("portable"));

    let host = temp_schema("host.binal", "struct S { id: host(0, bytes size 16) }");
    let (ok, out, _) = binal(&["check", host.to_str().unwrap()]);
    assert!(ok);
    assert!(
        out.contains("not portable: it uses\n  S.id: host conversion 0"),
        "{out}"
    );
}

#[test]
fn check_reports_schema_errors_with_their_position() {
    let bad = temp_schema("bad.binal", "struct S { x: u8, y: [u8; z] }");
    let (ok, _, err) = binal(&["check", bad.to_str().unwrap()]);
    assert!(!ok);
    assert!(err.contains('z'), "{err}");
}

#[test]
fn fmt_is_canonical_and_json_round_trips() {
    let tiff = formats().join("tiff.binal");
    let (ok, printed, err) = binal(&["fmt", tiff.to_str().unwrap()]);
    assert!(ok, "{err}");
    let again = temp_schema("again.binal", &printed);
    let (_, reprinted, _) = binal(&["fmt", again.to_str().unwrap()]);
    assert_eq!(printed, reprinted);
    let (ok, json, _) = binal(&["json", tiff.to_str().unwrap()]);
    assert!(ok);
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(json["version"], 1);
}

#[test]
fn decode_prints_values_and_encode_restores_the_bytes() {
    let schema = formats().join("pcapng.binal");
    let input = formats().join("fixtures/capture.pcapng");
    let (ok, json, err) = binal(&[
        "decode",
        schema.to_str().unwrap(),
        "Pcapng",
        input.to_str().unwrap(),
    ]);
    assert!(ok, "{err}");
    let value = temp_schema("value.json", &json);
    let out = std::env::temp_dir().join(format!("binal-cli-{}/out.pcapng", std::process::id()));
    let (ok, _, err) = binal(&[
        "encode",
        schema.to_str().unwrap(),
        "Pcapng",
        value.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "{err}");
    assert_eq!(std::fs::read(out).unwrap(), std::fs::read(input).unwrap());
}
