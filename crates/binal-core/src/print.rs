//! Printing a schema back to `.binal` text.
//!
//! The output is canonical and parses back to an equal [`Schema`], so a
//! schema built by any front end (JSON, a language binding) can be
//! shown, diffed, and stored in the text syntax.

use std::fmt::Write;

use crate::schema::*;

/// The schema as `.binal` source text.
pub fn schema(s: &Schema) -> String {
    let mut out = String::new();
    for (i, def) in s.types.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        type_def(&mut out, def);
    }
    out
}

fn type_def(out: &mut String, def: &TypeDef) {
    let params = if def.params.is_empty() {
        String::new()
    } else {
        let list: Vec<String> = def
            .params
            .iter()
            .map(|p| {
                let kind = match p.kind {
                    ValueKind::Int => "int",
                    ValueKind::Bool => "bool",
                    ValueKind::Bytes => "bytes",
                    ValueKind::Str => "str",
                    ValueKind::Space => "space",
                    ValueKind::Any => "any",
                };
                format!("{}: {kind}", p.name)
            })
            .collect();
        format!("({})", list.join(", "))
    };
    match &def.body {
        TypeBody::Struct(s) => {
            let _ = writeln!(out, "struct {}{params} {{", def.name);
            for m in &s.members {
                out.push_str("    ");
                match m {
                    Member::ByteOrder(e) => {
                        let _ = write!(out, "byte_order {}", expr(e));
                    }
                    Member::BitOrder(o) => {
                        let _ = write!(
                            out,
                            "bit_order {}",
                            if *o == BitOrder::Msb { "msb" } else { "lsb" }
                        );
                    }
                    Member::Field(f) => field(out, f),
                    Member::Seek(e) => {
                        let _ = write!(out, "seek {}", expr(e));
                    }
                    Member::Let { name, value } => {
                        let _ = write!(out, "let {name} = {}", expr(value));
                    }
                }
                out.push_str(",\n");
            }
            out.push_str("}\n");
        }
        TypeBody::Enum(e) => {
            let open = if e.open { "open " } else { "" };
            let repr = if e.packed {
                ty(&Type::Bits {
                    width: Expr::Int(e.repr.bits as i128),
                    signed: e.repr.signed,
                })
            } else {
                ty(&Type::Int(e.repr))
            };
            let _ = writeln!(out, "{open}enum {}: {repr} {{", def.name);
            for v in &e.variants {
                let _ = writeln!(out, "    {} = {},", v.name, v.value);
            }
            out.push_str("}\n");
        }
        TypeBody::Alias(t) => {
            let _ = writeln!(out, "type {}{params} = {}", def.name, ty(t));
        }
    }
}

fn field(out: &mut String, f: &Field) {
    let _ = write!(out, "{}: {}", f.name, ty(&f.ty));
    if let Some(e) = &f.condition {
        let _ = write!(out, " if {}", expr(e));
    }
    if let Some(e) = &f.position {
        let _ = write!(out, " at {}", expr(e));
    }
    if let Some(e) = &f.align {
        let _ = write!(out, " align {}", expr(e));
    }
    if let Some(e) = &f.value {
        let _ = write!(out, " = {}", expr(e));
    }
    for e in &f.checks {
        let _ = write!(out, " where {}", expr(e));
    }
}

/// A field as it is declared, without the comma after it.
pub(crate) fn field_decl(f: &Field) -> String {
    let mut out = String::new();
    field(&mut out, f);
    out
}

/// A type as `.binal` text.
pub fn ty(t: &Type) -> String {
    match t {
        Type::Int(i) => {
            let order = match i.byte_order {
                Some(ByteOrder::Little) => "le",
                Some(ByteOrder::Big) => "be",
                None => "",
            };
            format!("{}{}{order}", if i.signed { "i" } else { "u" }, i.bits)
        }
        Type::Bits { width, signed } => format!(
            "{}({})",
            if *signed { "sbits" } else { "bits" },
            expr(width)
        ),
        Type::Float { format, byte_order } => {
            let name = match format {
                FloatFormat::Binary16 => "f16",
                FloatFormat::Bfloat16 => "bf16",
                FloatFormat::Binary32 => "f32",
                FloatFormat::Binary64 => "f64",
            };
            let order = match byte_order {
                Some(ByteOrder::Little) => "le",
                Some(ByteOrder::Big) => "be",
                None => "",
            };
            format!("{name}{order}")
        }
        Type::Bool => "bool".into(),
        Type::Flag => "flag".into(),
        Type::VarInt(k) => match k {
            VarIntKind::Uleb128 => "uleb128".into(),
            VarIntKind::Sleb128 => "sleb128".into(),
            VarIntKind::Vlq => "vlq".into(),
            VarIntKind::Zigzag { bits: None } => "zigzag".into(),
            VarIntKind::Zigzag { bits: Some(b) } => format!("zigzag{b}"),
            VarIntKind::Sqlite => "sqlite_varint".into(),
        },
        Type::Bytes => "bytes".into(),
        Type::Str(Encoding::Utf8) => "str".into(),
        Type::Str(e) => format!("str({})", e.name()),
        Type::Array { element, count } => {
            let count = match count {
                Count::Exact(e) => expr(e),
                Count::Prefix(t) => format!("prefix {}", ty(t)),
                Count::Rest => "rest".into(),
                Count::Until(e) => format!("until {}", expr(e)),
                Count::Terminated(e) => format!("terminated {}", expr(e)),
            };
            format!("[{}; {count}]", ty(element))
        }
        Type::Named { name, args } => {
            if args.is_empty() {
                name.clone()
            } else {
                format!(
                    "{name}({})",
                    args.iter().map(expr).collect::<Vec<_>>().join(", ")
                )
            }
        }
        Type::Match { selector, arms } => {
            let arms: Vec<String> = arms
                .iter()
                .map(|a| {
                    let pattern = a.pattern.as_ref().map_or("_".to_string(), expr);
                    format!("{pattern} => {}", ty(&a.ty))
                })
                .collect();
            format!("match {} {{ {} }}", expr(selector), arms.join(", "))
        }
        Type::Space {
            codec,
            inner,
            gather,
        } => {
            let codec = match codec {
                None => "",
                Some(Codec::Deflate) => "(deflate)",
                Some(Codec::Zlib) => "(zlib)",
                Some(Codec::Reverse) => "(reverse)",
            };
            let pieces: Vec<String> = gather
                .iter()
                .map(|p| match p {
                    Piece::Field(f) => f.clone(),
                    Piece::Follow {
                        field,
                        content,
                        next,
                        chunk,
                    } => format!("follow({field}, {content}, {next}, {})", expr(chunk)),
                })
                .collect();
            let gather = if pieces.is_empty() {
                String::new()
            } else {
                format!(" gather({})", pieces.join(", "))
            };
            format!("space{codec} {}{gather}", ty(inner))
        }
        Type::Ref(r) => {
            let mut opts = vec![ty(&Type::Int(r.storage))];
            if let Some(b) = &r.base {
                opts.push(format!("base {}", expr(b)));
            }
            if let Some(u) = &r.unit {
                opts.push(format!("unit {}", expr(u)));
            }
            if let Some(n) = r.null {
                opts.push(format!("null {n}"));
            }
            if let Some(s) = &r.space {
                opts.push(format!("in {s}"));
            }
            if let Some(a) = r.align {
                opts.push(format!("align {a}"));
            }
            if r.intern {
                opts.push("intern".into());
            }
            let target = ty(&Type::Named {
                name: r.target.clone(),
                args: r.args.clone(),
            });
            format!("ref({}) {target}", opts.join(", "))
        }
        Type::Either(arms) => format!(
            "either({})",
            arms.iter().map(ty).collect::<Vec<_>>().join(", ")
        ),
        Type::Host { codec, storage } => format!("host({codec}, {})", ty(storage)),
        Type::Framed { inner, frame } => {
            // A frame binds to the type before it; a match or framed
            // prefix type is parenthesis-free because frames only
            // follow primary types.
            let frame = match frame {
                Frame::Size(e) => format!("size {}", expr(e)),
                Frame::Prefix(t) => format!("prefix {}", ty(t)),
                Frame::Terminated(b) => format!("terminated {}", bytes_literal(b)),
                Frame::Padded { size, pad: 0 } => format!("padded {}", expr(size)),
                Frame::Padded { size, pad } => format!("padded {} with {pad}", expr(size)),
            };
            format!("{} {frame}", ty(inner))
        }
    }
}

fn bytes_literal(b: &[u8]) -> String {
    let mut s = String::from("b\"");
    for &byte in b {
        match byte {
            b'"' => s.push_str("\\\""),
            b'\\' => s.push_str("\\\\"),
            0x20..=0x7e => s.push(byte as char),
            _ => {
                let _ = write!(s, "\\x{byte:02x}");
            }
        }
    }
    s.push('"');
    s
}

fn str_literal(text: &str) -> String {
    let mut s = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\t' => s.push_str("\\t"),
            '\r' => s.push_str("\\r"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(s, "\\x{:02x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

/// An expression as `.binal` text, parenthesized only where needed.
pub fn expr(e: &Expr) -> String {
    expr_at(e, 0)
}

fn level(op: BinaryOp) -> u8 {
    use BinaryOp::*;
    match op {
        Or => 1,
        And => 2,
        Eq | Ne | Lt | Le | Gt | Ge => 3,
        BitOr => 4,
        BitXor => 5,
        BitAnd => 6,
        Shl | Shr => 7,
        Add | Sub => 8,
        Mul | Div | Rem => 9,
    }
}

fn symbol(op: BinaryOp) -> &'static str {
    use BinaryOp::*;
    match op {
        Add => "+",
        Sub => "-",
        Mul => "*",
        Div => "/",
        Rem => "%",
        Shl => "<<",
        Shr => ">>",
        BitAnd => "&",
        BitOr => "|",
        BitXor => "^",
        Eq => "==",
        Ne => "!=",
        Lt => "<",
        Le => "<=",
        Gt => ">",
        Ge => ">=",
        And => "&&",
        Or => "||",
    }
}

/// Print `e` in a context that binds at least as tight as `min`.
fn expr_at(e: &Expr, min: u8) -> String {
    let (text, own) = match e {
        Expr::Int(v) => (v.to_string(), 11),
        Expr::Bool(b) => (b.to_string(), 11),
        Expr::Bytes(b) => (bytes_literal(b), 11),
        Expr::Str(s) => (str_literal(s), 11),
        Expr::ByteOrder(ByteOrder::Little) => ("little".into(), 11),
        Expr::ByteOrder(ByteOrder::Big) => ("big".into(), 11),
        Expr::Name(n) => (n.clone(), 11),
        Expr::Variant { ty, variant } => (format!("{ty}.{variant}"), 11),
        Expr::Member(base, name) => (format!("{}.{name}", expr_at(base, 11)), 11),
        Expr::Index(base, index) => (format!("{}[{}]", expr_at(base, 11), expr(index)), 11),
        Expr::Call(b, args) => (
            format!(
                "{}({})",
                b.name(),
                args.iter().map(expr).collect::<Vec<_>>().join(", ")
            ),
            11,
        ),
        Expr::Unary(op, inner) => {
            let sym = match op {
                UnaryOp::Neg => "-",
                UnaryOp::Not => "!",
                UnaryOp::BitNot => "~",
            };
            (format!("{sym}{}", expr_at(inner, 10)), 10)
        }
        Expr::Binary(op, a, b) => {
            let l = level(*op);
            // Left-associative: the right operand needs a tighter context.
            (
                format!("{} {} {}", expr_at(a, l), symbol(*op), expr_at(b, l + 1)),
                l,
            )
        }
        Expr::Cond(c, a, b) => (format!("{} ? {} : {}", expr_at(c, 1), expr(a), expr(b)), 0),
        Expr::Host { function, args } => (
            format!(
                "host({function}{})",
                args.iter()
                    .map(|a| format!(", {}", expr(a)))
                    .collect::<String>()
            ),
            11,
        ),
        Expr::Float(v) => (format!("{v:?}"), 11),
    };
    if own < min { format!("({text})") } else { text }
}

#[cfg(test)]
mod tests {
    use crate::parse::parse;

    #[test]
    fn round_trips() {
        let src = r#"
            open enum Kind: u8 { data = 1, ack = 2 }
            enum Flags: bits(16) { a = 1 }
            type Word(wide: bool) = match wide { true => u64, false => u32 }
            struct Packet(wide: bool) {
                byte_order big,
                bit_order lsb,
                kind: Kind,
                len: u16 = sizeof(payload),
                word: Word(wide),
                payload: bytes size len - 2 if kind == Kind.data && (len & 1) == 0,
                name: str(utf16le) terminated b"\x00\x00",
                pad: bytes padded 8 with 32,
                items: [u8; until it == 0] at 16 align 4,
                _: u32le = crc32(bytesof(kind, len)) where (1 + 2) * 3 > 0,
                next: [Kind; terminated Kind.ack],
                let double = len * 2,
                seek double,
                x: u8 = len > 3 ? 1 : 2,
                pool: space(zlib) bytes size 4,
                g: space(zlib) Kind gather(pad, follow(p, a, b, len * 2)),
                p: ref(u32, base start(), unit 4, null 0, in pool, align 2, intern) Word(true),
                h: host(3, bytes size 16) size 20,
                hn: u8 = host(0) + host(1, len, x * 2),
            }
        "#;
        let schema = parse(src).unwrap();
        let printed = super::schema(&schema);
        let reparsed =
            parse(&printed).unwrap_or_else(|e| panic!("{}\n{printed}", e.render(&printed)));
        assert_eq!(super::schema(&reparsed), printed);
        assert_eq!(reparsed, schema, "{printed}");
    }
}
