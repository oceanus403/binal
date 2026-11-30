//! `binal`: check, format, decode, and encode with `.binal` schemas.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use binal_core::{Entry, Program, Value};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "binal",
    version,
    about = "Declarative binary formats: check, format, decode, and encode"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compile a schema and list its types, reporting any error.
    Check { schema: PathBuf },
    /// Print a schema in canonical `.binal` form.
    Fmt { schema: PathBuf },
    /// Print a schema in its JSON form, for other tools and languages.
    Json { schema: PathBuf },
    /// Decode a file and print the value as JSON.
    Decode {
        schema: PathBuf,
        /// The type to decode, such as `Elf`.
        r#type: String,
        input: PathBuf,
        /// A type argument as JSON (`3`, `true`, `"text"`), in order.
        #[arg(long = "arg")]
        args: Vec<String>,
        /// Decode a value at the start of the file and ignore the rest.
        #[arg(long)]
        prefix: bool,
        /// Print a document: references as `{"$ref": id}` and every
        /// object once, with its type, space, and address. Shared and
        /// cyclic references need this.
        #[arg(long)]
        document: bool,
    },
    /// Print where every field and object of a file lies, and the bytes
    /// no field describes.
    Inspect {
        schema: PathBuf,
        r#type: String,
        input: PathBuf,
        #[arg(long = "arg")]
        args: Vec<String>,
    },
    /// Encode a JSON value (as printed by `decode`) to a file.
    Encode {
        schema: PathBuf,
        r#type: String,
        /// The value as JSON; `-` reads standard input.
        value: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long = "arg")]
        args: Vec<String>,
        /// Encode over this file: bytes the schema does not describe keep
        /// their contents.
        #[arg(long)]
        over: Option<PathBuf>,
    },
}

type Result<T> = std::result::Result<T, String>;

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// Write to standard output. A closed pipe (`binal decode ... | head`)
/// ends the output early; it is not an error.
fn emit(text: &str) -> Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => {
            Err(format!("cannot write output: {e}"))
        }
        _ => Ok(()),
    }
}

fn read(path: &Path) -> Result<String> {
    if path == Path::new("-") {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)
            .map_err(|e| format!("cannot read standard input: {e}"))?;
        return Ok(s);
    }
    std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

fn load(path: &Path) -> Result<Program> {
    let source = read(path)?;
    let parsed = if path.extension().is_some_and(|e| e == "json") {
        Program::from_json(&source)
    } else {
        Program::from_source(&source)
    };
    parsed.map_err(|e| format!("{}: {}", path.display(), e.render(&source)))
}

fn entry<'p>(program: &'p Program, name: &str, args: &[String]) -> Result<Entry<'p>> {
    let entry = program.entry(name).map_err(|e| e.to_string())?;
    if args.is_empty() {
        return Ok(entry);
    }
    let values = args
        .iter()
        .map(|a| {
            let json =
                serde_json::from_str(a).map_err(|e| format!("argument `{a}` is not JSON: {e}"))?;
            Value::from_json(&json)
        })
        .collect::<Result<Vec<_>>>()?;
    entry.with_args(values).map_err(|e| e.to_string())
}

/// The error `e` of decoding `data`, explained against the schema.
fn explain(entry: &Entry<'_>, data: bytes::Bytes, input: &Path, e: &binal_core::Error) -> String {
    let text = entry.inspect(data).explain();
    let text = text.unwrap_or_else(|| format!("error: {e}\n"));
    format!("{}: {}", input.display(), text.trim_end())
}

fn map_file(path: &Path) -> Result<bytes::Bytes> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    // SAFETY: the map is read-only; a file modified while it is
    // being decoded may decode inconsistently but cannot corrupt memory
    // beyond what any concurrent reader sees.
    let map = unsafe { memmap2::Mmap::map(&file) }
        .map_err(|e| format!("cannot map {}: {e}", path.display()))?;
    Ok(bytes::Bytes::from_owner(map))
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Check { schema } => {
            let program = load(&schema)?;
            let mut out = String::new();
            for name in program.type_names() {
                match program.entry(name).ok().and_then(|e| e.fixed_size()) {
                    Some(size) => out.push_str(&format!("{name} ({size} bytes)\n")),
                    None => out.push_str(&format!("{name}\n")),
                }
            }
            // Host parts only run with the binding that defined them.
            let host = program.schema().host_parts();
            if host.is_empty() {
                out.push_str("portable\n");
            } else {
                out.push_str("not portable: it uses\n");
                for part in host {
                    out.push_str(&format!("  {part}\n"));
                }
            }
            emit(&out)?;
        }
        Command::Fmt { schema } => emit(&binal_core::print::schema(load(&schema)?.schema()))?,
        Command::Json { schema } => {
            let json =
                serde_json::to_string_pretty(load(&schema)?.schema()).map_err(|e| e.to_string())?;
            emit(&format!("{json}\n"))?;
        }
        Command::Decode {
            schema,
            r#type,
            input,
            args,
            prefix,
            document,
        } => {
            let program = load(&schema)?;
            let entry = entry(&program, &r#type, &args)?;
            let data = map_file(&input)?;
            let failed = |e| explain(&entry, data.clone(), &input, &e);
            if document {
                let mut doc = entry.open(data.clone()).map_err(failed)?;
                doc.resolve_all().map_err(failed)?;
                let objects: serde_json::Map<String, serde_json::Value> = doc
                    .objects()
                    .map(|(id, o)| {
                        let object = serde_json::json!({
                            "type": &*o.type_name,
                            "space": o.space,
                            "address": o.address,
                            "size": o.size,
                            "value": o.value.to_json(),
                        });
                        (id.0.to_string(), object)
                    })
                    .collect();
                let json = serde_json::json!({ "root": doc.root().to_json(), "objects": objects });
                return emit(&format!(
                    "{}\n",
                    serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?
                ));
            }
            let value = if prefix {
                entry.decode_prefix(data.clone()).map(|(v, _)| v)
            } else {
                entry.decode(data.clone())
            }
            .map_err(failed)?;
            emit(&format!(
                "{}\n",
                serde_json::to_string_pretty(&value.to_json()).map_err(|e| e.to_string())?
            ))?;
        }
        Command::Inspect {
            schema,
            r#type,
            input,
            args,
        } => {
            let program = load(&schema)?;
            let found = entry(&program, &r#type, &args)?.inspect(map_file(&input)?);
            emit(&found.layout())?;
            if let Some(text) = found.explain() {
                return Err(format!("{}: {}", input.display(), text.trim_end()));
            }
        }
        Command::Encode {
            schema,
            r#type,
            value,
            output,
            args,
            over,
        } => {
            let program = load(&schema)?;
            let entry = entry(&program, &r#type, &args)?;
            let json = serde_json::from_str(&read(&value)?)
                .map_err(|e| format!("{}: invalid JSON: {e}", value.display()))?;
            let value = Value::from_json(&json)?;
            let bytes = match over {
                Some(base) => {
                    let base = std::fs::read(&base)
                        .map_err(|e| format!("cannot read {}: {e}", base.display()))?;
                    entry.encode_over(&base, &value)
                }
                None => entry.encode(&value),
            }
            .map_err(|e| e.to_string())?;
            std::fs::write(&output, bytes)
                .map_err(|e| format!("cannot write {}: {e}", output.display()))?;
        }
    }
    Ok(())
}
