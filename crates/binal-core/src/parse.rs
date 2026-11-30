//! The `.binal` text syntax.
//!
//! ```text
//! enum Kind: u8 { data = 1, ack = 2 }
//!
//! struct Packet {
//!     byte_order big,
//!     kind: Kind,
//!     length: u16 = sizeof(payload),
//!     payload: bytes size length,
//!     crc: u32 = crc32(bytesof(kind, length, payload)),
//! }
//! ```
//!
//! The grammar is small enough to parse by recursive descent with one
//! token of lookahead. Struct members are separated by commas; a field
//! is `name: type` followed by any of `if`, `at`, `align`, `=`, and
//! `where` clauses. Expression precedence follows Rust: comparisons
//! bind looser than bitwise operators, so `flags & 1 == 0` means
//! `(flags & 1) == 0`.

use crate::error::SchemaError;
use crate::schema::*;

/// Parse `.binal` source text into a [`Schema`].
pub fn parse(source: &str) -> Result<Schema, SchemaError> {
    let tokens = lex(source)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
    };
    let mut types = Vec::new();
    while !parser.at(&Tok::Eof) {
        types.push(parser.item()?);
    }
    Ok(Schema {
        version: crate::schema::SCHEMA_VERSION,
        types,
    })
}

// -- Lexer ------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Int(i128),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Punct(&'static str),
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    tok: Tok,
    span: Span,
}

const PUNCTS: &[&str] = &[
    "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "=>", "{", "}", "(", ")", "[", "]", ",", ":",
    ";", ".", "=", "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "<", ">", "?",
];

fn lex(src: &str) -> Result<Vec<Token>, SchemaError> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if src[i..].starts_with("//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        if c == b'b' && bytes.get(i + 1) == Some(&b'"') {
            let (text, end) = lex_string(src, i + 1)?;
            out.push(Token {
                tok: Tok::Bytes(text),
                span: Span { start, end },
            });
            i = end;
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                tok: Tok::Ident(src[start..i].to_string()),
                span: Span { start, end: i },
            });
            continue;
        }
        if c.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            // A float literal: digits, a point, digits (and an exponent).
            if bytes.get(i) == Some(&b'.')
                && bytes.get(i + 1).is_some_and(|b| b.is_ascii_digit())
                && !src[start..i].starts_with("0x")
            {
                i += 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit()
                        || bytes[i] == b'_'
                        || bytes[i] == b'e'
                        || bytes[i] == b'E'
                        || ((bytes[i] == b'-' || bytes[i] == b'+')
                            && matches!(bytes[i - 1], b'e' | b'E')))
                {
                    i += 1;
                }
                let text: String = src[start..i].chars().filter(|&c| c != '_').collect();
                let span = Span { start, end: i };
                let v = text.parse::<f64>().map_err(|_| {
                    SchemaError::at(span, format!("invalid float literal `{text}`"))
                })?;
                out.push(Token {
                    tok: Tok::Float(v),
                    span,
                });
                continue;
            }
            let text: String = src[start..i].chars().filter(|&c| c != '_').collect();
            let span = Span { start, end: i };
            let parsed = if let Some(hex) = text.strip_prefix("0x") {
                i128::from_str_radix(hex, 16)
            } else if let Some(bin) = text.strip_prefix("0b") {
                i128::from_str_radix(bin, 2)
            } else if let Some(oct) = text.strip_prefix("0o") {
                i128::from_str_radix(oct, 8)
            } else {
                text.parse::<i128>()
            };
            let value = parsed.map_err(|_| {
                SchemaError::at(
                    span,
                    format!("invalid integer literal `{}`", &src[start..i]),
                )
            })?;
            out.push(Token {
                tok: Tok::Int(value),
                span,
            });
            continue;
        }
        if c == b'"' {
            let (text, end) = lex_string(src, i)?;
            let span = Span { start, end };
            let text = String::from_utf8(text).map_err(|_| {
                SchemaError::at(
                    span,
                    "string literal is not valid UTF-8; use b\"...\" for bytes",
                )
            })?;
            out.push(Token {
                tok: Tok::Str(text),
                span,
            });
            i = end;
            continue;
        }
        match PUNCTS.iter().find(|p| src[i..].starts_with(**p)) {
            Some(p) => {
                i += p.len();
                out.push(Token {
                    tok: Tok::Punct(p),
                    span: Span { start, end: i },
                });
            }
            None => {
                let ch = src[i..].chars().next().unwrap();
                return Err(SchemaError::at(
                    Span {
                        start,
                        end: start + ch.len_utf8(),
                    },
                    format!("unexpected character `{ch}`"),
                ));
            }
        }
    }
    out.push(Token {
        tok: Tok::Eof,
        span: Span {
            start: src.len(),
            end: src.len(),
        },
    });
    Ok(out)
}

/// Lex a `"..."` literal starting at the opening quote; returns the
/// raw bytes and the index after the closing quote.
fn lex_string(src: &str, open: usize) -> Result<(Vec<u8>, usize), SchemaError> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = open + 1;
    loop {
        let Some(&c) = bytes.get(i) else {
            return Err(SchemaError::at(
                Span {
                    start: open,
                    end: src.len(),
                },
                "unterminated string literal",
            ));
        };
        match c {
            b'"' => return Ok((out, i + 1)),
            b'\\' => {
                let esc_start = i;
                i += 1;
                let Some(e) = src[i..].chars().next() else {
                    continue;
                };
                i += e.len_utf8();
                match e {
                    'n' => out.push(b'\n'),
                    'r' => out.push(b'\r'),
                    't' => out.push(b'\t'),
                    '0' => out.push(0),
                    '\\' => out.push(b'\\'),
                    '"' => out.push(b'"'),
                    'x' => {
                        let hex = src
                            .get(i..i + 2)
                            .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
                            .and_then(|h| u8::from_str_radix(h, 16).ok());
                        let Some(v) = hex else {
                            return Err(SchemaError::at(
                                Span {
                                    start: esc_start,
                                    end: i,
                                },
                                "`\\x` needs two hex digits",
                            ));
                        };
                        out.push(v);
                        i += 2;
                    }
                    _ => {
                        return Err(SchemaError::at(
                            Span {
                                start: esc_start,
                                end: i,
                            },
                            format!("unknown escape `\\{e}`"),
                        ));
                    }
                }
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
}

// -- Parser -----------------------------------------------------------------

/// Words that are values in expressions, so they cannot name fields
/// or types. Every other keyword is contextual: `size` and `type` are
/// ordinary field names, as real formats need.
const RESERVED: &[&str] = &["true", "false", "little", "big", "it"];

/// How deeply expressions and types may nest. Deeper nesting is a
/// schema error rather than a stack overflow in whatever walks it.
pub const MAX_NESTING: usize = 256;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// How deeply the expression or type being parsed nests so far.
    depth: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos].tok
    }

    fn span(&self) -> Span {
        self.tokens[self.pos].span
    }

    fn prev_end(&self) -> usize {
        self.tokens[self.pos.saturating_sub(1)].span.end
    }

    fn at(&self, tok: &Tok) -> bool {
        self.peek() == tok
    }

    fn at_punct(&self, p: &str) -> bool {
        matches!(self.peek(), Tok::Punct(q) if *q == p)
    }

    fn at_word(&self, w: &str) -> bool {
        matches!(self.peek(), Tok::Ident(s) if s == w)
    }

    fn bump(&mut self) -> Tok {
        let tok = self.tokens[self.pos].tok.clone();
        if !matches!(tok, Tok::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn eat_punct(&mut self, p: &str) -> bool {
        if self.at_punct(p) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_word(&mut self, w: &str) -> bool {
        if self.at_word(w) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn error(&self, message: impl Into<String>) -> SchemaError {
        SchemaError::at(self.span(), message)
    }

    fn found(&self) -> String {
        match self.peek() {
            Tok::Ident(s) => format!("`{s}`"),
            Tok::Int(v) => format!("`{v}`"),
            Tok::Float(v) => format!("`{v}`"),
            Tok::Str(_) => "a string".into(),
            Tok::Bytes(_) => "a byte string".into(),
            Tok::Punct(p) => format!("`{p}`"),
            Tok::Eof => "end of input".into(),
        }
    }

    fn expect_punct(&mut self, p: &str) -> Result<(), SchemaError> {
        if self.eat_punct(p) {
            Ok(())
        } else {
            Err(self.error(format!("expected `{p}`, found {}", self.found())))
        }
    }

    fn expect_word(&mut self, w: &str) -> Result<(), SchemaError> {
        if self.eat_word(w) {
            Ok(())
        } else {
            Err(self.error(format!("expected `{w}`, found {}", self.found())))
        }
    }

    /// An identifier that is not a keyword.
    fn name(&mut self, what: &str) -> Result<String, SchemaError> {
        match self.peek() {
            Tok::Ident(s) if !RESERVED.contains(&s.as_str()) => {
                let s = s.clone();
                self.pos += 1;
                Ok(s)
            }
            Tok::Ident(s) => {
                Err(self.error(format!("`{s}` is reserved and cannot be used as {what}")))
            }
            _ => Err(self.error(format!("expected {what}, found {}", self.found()))),
        }
    }

    /// Parse comma-separated items until `close`, allowing a trailing comma.
    fn list<T>(
        &mut self,
        close: &str,
        mut item: impl FnMut(&mut Self) -> Result<T, SchemaError>,
    ) -> Result<Vec<T>, SchemaError> {
        let mut items = Vec::new();
        while !self.eat_punct(close) {
            items.push(item(self)?);
            if !self.eat_punct(",") {
                self.expect_punct(close)?;
                break;
            }
        }
        Ok(items)
    }

    fn item(&mut self) -> Result<TypeDef, SchemaError> {
        let start = self.span().start;
        let (name, params, body) = if self.eat_word("struct") {
            let name = self.name("a type name")?;
            let params = self.params()?;
            self.expect_punct("{")?;
            let members = self.list("}", |p| p.member())?;
            (name, params, TypeBody::Struct(Struct { members }))
        } else if self.at_word("enum") || self.at_word("open") {
            let open = self.eat_word("open");
            self.expect_word("enum")?;
            let name = self.name("a type name")?;
            self.expect_punct(":")?;
            let repr_span = self.span();
            let (repr, packed) = match self.ty_primary()? {
                Type::Int(t) => (t, false),
                Type::Bits {
                    width: Expr::Int(w),
                    signed,
                } if (1..=128).contains(&w) => (
                    IntType {
                        bits: w as u32,
                        signed,
                        byte_order: None,
                    },
                    true,
                ),
                _ => {
                    return Err(SchemaError::at(
                        repr_span,
                        "an enum is backed by an integer type such as `u8`, or a bit field such as `bits(16)`",
                    ));
                }
            };
            self.expect_punct("{")?;
            let variants = self.list("}", |p| {
                // Variants are always qualified (`Kind.little`), so even
                // reserved words are unambiguous here.
                let name = match p.bump() {
                    Tok::Ident(s) => s,
                    _ => {
                        return Err(SchemaError::at(
                            p.tokens[p.pos - 1].span,
                            "expected a variant name",
                        ));
                    }
                };
                p.expect_punct("=")?;
                let negative = p.eat_punct("-");
                match p.bump() {
                    Tok::Int(v) => Ok(Variant {
                        name,
                        value: if negative { -v } else { v },
                    }),
                    _ => Err(SchemaError::at(
                        p.tokens[p.pos - 1].span,
                        "expected an integer variant value",
                    )),
                }
            })?;
            (
                name,
                Vec::new(),
                TypeBody::Enum(Enum {
                    repr,
                    packed,
                    open,
                    variants,
                }),
            )
        } else if self.eat_word("type") {
            let name = self.name("a type name")?;
            let params = self.params()?;
            self.expect_punct("=")?;
            let ty = self.ty()?;
            (name, params, TypeBody::Alias(ty))
        } else {
            return Err(self.error(format!(
                "expected `struct`, `enum`, or `type`, found {}",
                self.found()
            )));
        };
        Ok(TypeDef {
            name,
            params,
            body,
            span: Span {
                start,
                end: self.prev_end(),
            },
        })
    }

    fn params(&mut self) -> Result<Vec<Param>, SchemaError> {
        if !self.eat_punct("(") {
            return Ok(Vec::new());
        }
        self.list(")", |p| {
            let name = p.name("a parameter name")?;
            p.expect_punct(":")?;
            let kind = match p.bump() {
                Tok::Ident(k) if k == "int" => ValueKind::Int,
                Tok::Ident(k) if k == "bool" => ValueKind::Bool,
                Tok::Ident(k) if k == "bytes" => ValueKind::Bytes,
                Tok::Ident(k) if k == "str" => ValueKind::Str,
                Tok::Ident(k) if k == "space" => ValueKind::Space,
                Tok::Ident(k) if k == "any" => ValueKind::Any,
                _ => {
                    return Err(SchemaError::at(
                        p.tokens[p.pos - 1].span,
                        "a parameter is `int`, `bool`, `bytes`, `str`, or `space`",
                    ));
                }
            };
            Ok(Param { name, kind })
        })
    }

    fn next_is_colon(&self) -> bool {
        matches!(
            self.tokens.get(self.pos + 1),
            Some(Token {
                tok: Tok::Punct(":"),
                ..
            })
        )
    }

    fn member(&mut self) -> Result<Member, SchemaError> {
        if self.at_word("byte_order") && !self.next_is_colon() {
            self.pos += 1;
            return Ok(Member::ByteOrder(self.expr()?));
        }
        if self.at_word("bit_order") && !self.next_is_colon() {
            self.pos += 1;
            return match self.bump() {
                Tok::Ident(w) if w == "msb" => Ok(Member::BitOrder(BitOrder::Msb)),
                Tok::Ident(w) if w == "lsb" => Ok(Member::BitOrder(BitOrder::Lsb)),
                _ => Err(SchemaError::at(
                    self.tokens[self.pos - 1].span,
                    "bit_order is `msb` or `lsb`",
                )),
            };
        }
        if self.at_word("seek") && !self.next_is_colon() {
            self.pos += 1;
            return Ok(Member::Seek(self.expr()?));
        }
        if self.at_word("let") && !self.next_is_colon() {
            self.pos += 1;
            let name = self.name("a binding name")?;
            self.expect_punct("=")?;
            return Ok(Member::Let {
                name,
                value: self.expr()?,
            });
        }
        let start = self.span().start;
        let name = self.name("a field name")?;
        self.expect_punct(":")?;
        let mut field = Field::new(name, self.ty()?);
        loop {
            let clause_span = self.span();
            let slot = if self.eat_word("if") {
                &mut field.condition
            } else if self.eat_word("at") {
                &mut field.position
            } else if self.eat_word("align") {
                &mut field.align
            } else if self.eat_punct("=") {
                &mut field.value
            } else if self.eat_word("where") {
                field.checks.push(self.expr()?);
                continue;
            } else {
                break;
            };
            if slot.is_some() {
                return Err(SchemaError::at(
                    clause_span,
                    "this clause is already given for the field",
                ));
            }
            *slot = Some(self.expr()?);
        }
        field.span = Span {
            start,
            end: self.prev_end(),
        };
        Ok(Member::Field(field))
    }

    /// A type with any frames that follow it.
    /// Enter one more level of nesting, or fail past [`MAX_NESTING`].
    fn nest<T>(
        &mut self,
        levels: usize,
        f: impl FnOnce(&mut Self) -> Result<T, SchemaError>,
    ) -> Result<T, SchemaError> {
        if self.depth + levels > MAX_NESTING {
            return Err(self.error(format!(
                "this nests more than {MAX_NESTING} levels deep; split it with `let`"
            )));
        }
        self.depth += levels;
        // Each level is a dozen frames (one per precedence level): grow
        // the stack as the decoder does, so the limit, not the
        // platform's stack, is what bounds nesting.
        let result = stacker::maybe_grow(64 * 1024, 1024 * 1024, || f(self));
        self.depth -= levels;
        result
    }

    fn ty(&mut self) -> Result<Type, SchemaError> {
        self.nest(1, Self::ty_framed)
    }

    fn ty_framed(&mut self) -> Result<Type, SchemaError> {
        let mut ty = self.ty_primary()?;
        loop {
            let frame = if self.eat_word("size") {
                Frame::Size(self.expr()?)
            } else if self.eat_word("prefix") {
                Frame::Prefix(Box::new(self.ty_primary()?))
            } else if self.eat_word("terminated") {
                Frame::Terminated(self.byte_literal()?)
            } else if self.eat_word("padded") {
                let size = self.expr()?;
                let pad = if self.eat_word("with") {
                    match self.bump() {
                        Tok::Int(v) if (0..=255).contains(&v) => v as u8,
                        _ => {
                            return Err(SchemaError::at(
                                self.tokens[self.pos - 1].span,
                                "the pad is one byte value, 0 to 255",
                            ));
                        }
                    }
                } else {
                    0
                };
                Frame::Padded { size, pad }
            } else {
                return Ok(ty);
            };
            ty = ty.framed(frame);
        }
    }

    /// The number of a host function or conversion.
    fn host_index(&mut self) -> Result<u32, SchemaError> {
        match self.bump() {
            Tok::Int(v) if (0..=u32::MAX as i128).contains(&v) => Ok(v as u32),
            _ => Err(SchemaError::at(
                self.tokens[self.pos - 1].span,
                "expected the host's number for this function or conversion",
            )),
        }
    }

    fn int_literal(&mut self) -> Result<i128, SchemaError> {
        let negative = self.eat_punct("-");
        match self.bump() {
            Tok::Int(v) => Ok(if negative { -v } else { v }),
            _ => Err(SchemaError::at(
                self.tokens[self.pos - 1].span,
                "expected an integer literal",
            )),
        }
    }

    fn byte_literal(&mut self) -> Result<Vec<u8>, SchemaError> {
        match self.bump() {
            Tok::Bytes(b) => Ok(b),
            Tok::Str(s) => Ok(s.into_bytes()),
            Tok::Int(v) if (0..=255).contains(&v) => Ok(vec![v as u8]),
            _ => Err(SchemaError::at(
                self.tokens[self.pos - 1].span,
                "expected a terminator: a byte value, \"text\", or b\"bytes\"",
            )),
        }
    }

    fn ty_primary(&mut self) -> Result<Type, SchemaError> {
        let span = self.span();
        if self.eat_punct("[") {
            let element = self.ty()?;
            self.expect_punct(";")?;
            let count = if self.eat_word("prefix") {
                Count::Prefix(Box::new(self.ty_primary()?))
            } else if self.eat_word("rest") {
                Count::Rest
            } else if self.eat_word("until") {
                Count::Until(self.expr()?)
            } else if self.eat_word("terminated") {
                Count::Terminated(self.expr()?)
            } else {
                Count::Exact(self.expr()?)
            };
            self.expect_punct("]")?;
            return Ok(Type::Array {
                element: Box::new(element),
                count,
            });
        }
        let word = match self.peek() {
            Tok::Ident(w) => w.clone(),
            _ => return Err(self.error(format!("expected a type, found {}", self.found()))),
        };
        self.pos += 1;
        if let Some(t) = scalar_type(&word) {
            return Ok(t);
        }
        match word.as_str() {
            "bits" | "sbits" => {
                self.expect_punct("(")?;
                let width = self.expr()?;
                self.expect_punct(")")?;
                Ok(Type::Bits {
                    width,
                    signed: word == "sbits",
                })
            }
            "str" => {
                if self.eat_punct("(") {
                    let enc_span = self.span();
                    let name = self.name("an encoding")?;
                    self.expect_punct(")")?;
                    let enc = Encoding::from_name(&name).ok_or_else(|| {
                        SchemaError::at(
                            enc_span,
                            format!("unknown encoding `{name}`; supported: utf8, ascii, latin1, utf16le, utf16be, utf32le, utf32be"),
                        )
                    })?;
                    Ok(Type::Str(enc))
                } else {
                    Ok(Type::Str(Encoding::Utf8))
                }
            }
            "space" => {
                let codec = if self.eat_punct("(") {
                    let span = self.span();
                    let name = self.name("a codec")?;
                    self.expect_punct(")")?;
                    Some(match name.as_str() {
                        "deflate" => Codec::Deflate,
                        "zlib" => Codec::Zlib,
                        "reverse" => Codec::Reverse,
                        _ => {
                            return Err(SchemaError::at(
                                span,
                                format!(
                                    "unknown codec `{name}`; supported: deflate, zlib, reverse"
                                ),
                            ));
                        }
                    })
                } else {
                    None
                };
                // Frames after the inner type bound the space itself.
                let inner = Box::new(self.ty_primary()?);
                let mut gather = Vec::new();
                if self.eat_word("gather") {
                    self.expect_punct("(")?;
                    gather = self.list(")", |p| {
                        if p.at_word("follow")
                            && matches!(
                                p.tokens.get(p.pos + 1),
                                Some(Token {
                                    tok: Tok::Punct("("),
                                    ..
                                })
                            )
                        {
                            p.pos += 2;
                            let field = p.name("a reference field")?;
                            p.expect_punct(",")?;
                            let content = p.name("the content field")?;
                            p.expect_punct(",")?;
                            let next = p.name("the next field")?;
                            p.expect_punct(",")?;
                            let chunk = p.expr()?;
                            p.expect_punct(")")?;
                            Ok(Piece::Follow {
                                field,
                                content,
                                next,
                                chunk,
                            })
                        } else {
                            Ok(Piece::Field(p.name("a field")?))
                        }
                    })?;
                    if gather.is_empty() {
                        return Err(self.error("`gather` needs at least one piece"));
                    }
                }
                Ok(Type::Space {
                    codec,
                    inner,
                    gather,
                })
            }
            "ref" => {
                self.expect_punct("(")?;
                let storage_span = self.span();
                let storage = match self.ty_primary()? {
                    Type::Int(t) if !t.signed => t,
                    _ => {
                        return Err(SchemaError::at(
                            storage_span,
                            "a reference is stored as an unsigned integer such as `u32`",
                        ));
                    }
                };
                let mut r = RefType {
                    storage,
                    target: String::new(),
                    args: Vec::new(),
                    base: None,
                    unit: None,
                    null: None,
                    space: None,
                    align: None,
                    intern: false,
                };
                while self.eat_punct(",") {
                    let span = self.span();
                    if self.eat_word("base") {
                        r.base = Some(self.expr()?);
                    } else if self.eat_word("unit") {
                        r.unit = Some(self.expr()?);
                    } else if self.eat_word("null") {
                        r.null = Some(self.int_literal()?);
                    } else if self.eat_word("in") {
                        r.space = Some(self.name("a space")?);
                    } else if self.eat_word("intern") {
                        r.intern = true;
                    } else if self.eat_word("align") {
                        r.align = Some(
                            self.int_literal()?
                                .try_into()
                                .map_err(|_| SchemaError::at(span, "the alignment is positive"))?,
                        );
                    } else {
                        return Err(SchemaError::at(
                            span,
                            format!(
                                "expected `base`, `unit`, `null`, `in`, `align`, or `intern`, found {}",
                                self.found()
                            ),
                        ));
                    }
                }
                self.expect_punct(")")?;
                let target_span = self.span();
                match self.ty_primary()? {
                    Type::Named { name, args } => {
                        r.target = name;
                        r.args = args;
                    }
                    _ => {
                        return Err(SchemaError::at(
                            target_span,
                            "a reference points to a named type; declare `type Name = ...` for other types",
                        ));
                    }
                }
                Ok(Type::Ref(Box::new(r)))
            }
            // `host(n, storage)`: the binding's conversion `n`, stored as
            // `storage`. Not portable.
            "host" => {
                self.expect_punct("(")?;
                let codec = self.host_index()?;
                self.expect_punct(",")?;
                let storage = self.ty()?;
                self.expect_punct(")")?;
                Ok(Type::Host {
                    codec,
                    storage: Box::new(storage),
                })
            }
            "either" => {
                self.expect_punct("(")?;
                let arms = self.list(")", |p| p.ty())?;
                if arms.len() < 2 {
                    return Err(SchemaError::at(span, "`either` needs at least two types"));
                }
                Ok(Type::Either(arms))
            }
            "match" => {
                let selector = self.expr()?;
                self.expect_punct("{")?;
                let arms = self.list("}", |p| {
                    let pattern = if p.eat_word("_") {
                        None
                    } else {
                        Some(p.expr()?)
                    };
                    p.expect_punct("=>")?;
                    Ok(Arm {
                        pattern,
                        ty: p.ty()?,
                    })
                })?;
                Ok(Type::Match { selector, arms })
            }
            w if RESERVED.contains(&w) => Err(SchemaError::at(
                span,
                format!("expected a type, found `{w}`"),
            )),
            _ => {
                let args = if self.eat_punct("(") {
                    self.list(")", |p| p.expr())?
                } else {
                    Vec::new()
                };
                Ok(Type::Named { name: word, args })
            }
        }
    }

    // -- Expressions ----------------------------------------------------------

    fn expr(&mut self) -> Result<Expr, SchemaError> {
        self.nest(1, Self::conditional)
    }

    fn conditional(&mut self) -> Result<Expr, SchemaError> {
        let cond = self.binary(0)?;
        if self.eat_punct("?") {
            let then = self.expr()?;
            self.expect_punct(":")?;
            let otherwise = self.expr()?;
            return Ok(Expr::Cond(
                Box::new(cond),
                Box::new(then),
                Box::new(otherwise),
            ));
        }
        Ok(cond)
    }

    fn binary(&mut self, min_level: u8) -> Result<Expr, SchemaError> {
        let mut lhs = self.unary()?;
        // A left-associated chain is built in this loop, not by
        // recursion, but each link is one more level of the tree.
        let mut chain = 0;
        while let Some((op, level)) = self.peek_binop() {
            if level < min_level {
                break;
            }
            self.pos += 1;
            chain += 1;
            let rhs = self.nest(chain, |p| p.binary(level + 1))?;
            // Comparisons do not chain: `a < b < c` is an error, not
            // `(a < b) < c`.
            if level == COMPARE
                && matches!(&lhs, Expr::Binary(prev, ..) if binop_level(*prev) == COMPARE)
            {
                return Err(SchemaError::at(
                    self.tokens[self.pos - 1].span,
                    "comparisons cannot be chained; combine them with `&&`",
                ));
            }
            lhs = Expr::binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn peek_binop(&self) -> Option<(BinaryOp, u8)> {
        let Tok::Punct(p) = self.peek() else {
            return None;
        };
        let op = match *p {
            "||" => BinaryOp::Or,
            "&&" => BinaryOp::And,
            "==" => BinaryOp::Eq,
            "!=" => BinaryOp::Ne,
            "<" => BinaryOp::Lt,
            "<=" => BinaryOp::Le,
            ">" => BinaryOp::Gt,
            ">=" => BinaryOp::Ge,
            "|" => BinaryOp::BitOr,
            "^" => BinaryOp::BitXor,
            "&" => BinaryOp::BitAnd,
            "<<" => BinaryOp::Shl,
            ">>" => BinaryOp::Shr,
            "+" => BinaryOp::Add,
            "-" => BinaryOp::Sub,
            "*" => BinaryOp::Mul,
            "/" => BinaryOp::Div,
            "%" => BinaryOp::Rem,
            _ => return None,
        };
        Some((op, binop_level(op)))
    }

    fn unary(&mut self) -> Result<Expr, SchemaError> {
        let op = if self.eat_punct("-") {
            UnaryOp::Neg
        } else if self.eat_punct("!") {
            UnaryOp::Not
        } else if self.eat_punct("~") {
            UnaryOp::BitNot
        } else {
            return self.postfix();
        };
        Ok(Expr::Unary(op, Box::new(self.nest(1, Self::unary)?)))
    }

    fn postfix(&mut self) -> Result<Expr, SchemaError> {
        let mut e = self.atom()?;
        loop {
            if self.eat_punct(".") {
                let member = match self.bump() {
                    Tok::Ident(s) => s,
                    _ => {
                        return Err(SchemaError::at(
                            self.tokens[self.pos - 1].span,
                            "expected a field name after `.`",
                        ));
                    }
                };
                e = Expr::Member(Box::new(e), member);
            } else if self.eat_punct("[") {
                let index = self.expr()?;
                self.expect_punct("]")?;
                e = Expr::Index(Box::new(e), Box::new(index));
            } else {
                return Ok(e);
            }
        }
    }

    fn atom(&mut self) -> Result<Expr, SchemaError> {
        let span = self.span();
        match self.bump() {
            Tok::Int(v) => Ok(Expr::Int(v)),
            Tok::Float(v) => Ok(Expr::Float(v)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::Bytes(b) => Ok(Expr::Bytes(b)),
            Tok::Punct("(") => {
                let e = self.expr()?;
                self.expect_punct(")")?;
                Ok(e)
            }
            Tok::Ident(w) => match w.as_str() {
                "true" => Ok(Expr::Bool(true)),
                "false" => Ok(Expr::Bool(false)),
                "little" => Ok(Expr::ByteOrder(ByteOrder::Little)),
                "big" => Ok(Expr::ByteOrder(ByteOrder::Big)),
                "it" => Ok(Expr::Name(w)),
                // `host(n, args...)`: the binding's function `n`. Not portable.
                "host" if self.at_punct("(") => {
                    self.pos += 1;
                    let function = self.host_index()?;
                    let mut args = Vec::new();
                    if self.eat_punct(",") {
                        args = self.list(")", |p| p.expr())?;
                    } else {
                        self.expect_punct(")")?;
                    }
                    Ok(Expr::Host { function, args })
                }
                _ if self.at_punct("(") => {
                    let builtin = Builtin::from_name(&w)
                        .ok_or_else(|| SchemaError::at(span, format!("unknown function `{w}`")))?;
                    self.pos += 1;
                    let args = self.list(")", |p| p.expr())?;
                    Ok(Expr::Call(builtin, args))
                }
                _ => Ok(Expr::Name(w)),
            },
            _ => {
                self.pos -= 1;
                Err(self.error(format!("expected an expression, found {}", self.found())))
            }
        }
    }
}

const COMPARE: u8 = 2;

fn binop_level(op: BinaryOp) -> u8 {
    use BinaryOp::*;
    match op {
        Or => 0,
        And => 1,
        Eq | Ne | Lt | Le | Gt | Ge => COMPARE,
        BitOr => 3,
        BitXor => 4,
        BitAnd => 5,
        Shl | Shr => 6,
        Add | Sub => 7,
        Mul | Div | Rem => 8,
    }
}

/// The built-in scalar type names: `u8`..`u128`, `i1`..`i128` with an
/// optional `le`/`be` suffix, floats, varints, `bool`, `flag`, `bytes`.
pub(crate) fn scalar_type(word: &str) -> Option<Type> {
    let (base, byte_order) = if let Some(b) = word.strip_suffix("le") {
        (b, Some(ByteOrder::Little))
    } else if let Some(b) = word.strip_suffix("be") {
        (b, Some(ByteOrder::Big))
    } else {
        (word, None)
    };
    if let Some(rest) = base.strip_prefix('u').or_else(|| base.strip_prefix('i'))
        && let Ok(bits) = rest.parse::<u32>()
        && (1..=128).contains(&bits)
        && !rest.starts_with('0')
    {
        let signed = base.starts_with('i');
        // A suffix only means something on a whole-byte, multi-byte integer.
        if byte_order.is_some() && (bits % 8 != 0 || bits == 8) {
            return None;
        }
        return Some(Type::Int(IntType {
            bits,
            signed,
            byte_order,
        }));
    }
    let float = match base {
        "f16" => Some(FloatFormat::Binary16),
        "bf16" => Some(FloatFormat::Bfloat16),
        "f32" => Some(FloatFormat::Binary32),
        "f64" => Some(FloatFormat::Binary64),
        _ => None,
    };
    if let Some(format) = float {
        return Some(Type::Float { format, byte_order });
    }
    if byte_order.is_some() {
        return None;
    }
    Some(match word {
        "bool" => Type::Bool,
        "flag" => Type::Flag,
        "bytes" => Type::Bytes,
        "uleb128" => Type::VarInt(VarIntKind::Uleb128),
        "sleb128" => Type::VarInt(VarIntKind::Sleb128),
        "vlq" => Type::VarInt(VarIntKind::Vlq),
        "zigzag" => Type::VarInt(VarIntKind::Zigzag { bits: None }),
        "zigzag32" => Type::VarInt(VarIntKind::Zigzag { bits: Some(32) }),
        "zigzag64" => Type::VarInt(VarIntKind::Zigzag { bits: Some(64) }),
        "sqlite_varint" => Type::VarInt(VarIntKind::Sqlite),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_struct_with_clauses() {
        let schema = parse(
            r#"
            enum Kind: u8 { data = 1, ack = 2 }
            struct Packet {
                byte_order big,
                kind: Kind,
                len: u16 = sizeof(payload),
                payload: bytes size len if kind == Kind.data,
                crc: u32le = crc32(bytesof(kind, len)) where crc != 0,
            }
            "#,
        )
        .unwrap();
        assert_eq!(schema.types.len(), 2);
        let TypeBody::Struct(s) = &schema.get("Packet").unwrap().body else {
            panic!()
        };
        let fields: Vec<_> = s.fields().collect();
        assert_eq!(fields.len(), 4);
        assert!(fields[2].condition.is_some());
        assert_eq!(fields[3].checks.len(), 1);
        assert_eq!(
            fields[3].ty,
            Type::Int(IntType {
                bits: 32,
                signed: false,
                byte_order: Some(ByteOrder::Little)
            })
        );
    }

    #[test]
    fn precedence_follows_rust() {
        let schema = parse("struct S { a: u8, b: u8 if a & 1 == 0 }").unwrap();
        let TypeBody::Struct(s) = &schema.types[0].body else {
            panic!()
        };
        let cond = s.fields().nth(1).unwrap().condition.clone().unwrap();
        let Expr::Binary(BinaryOp::Eq, lhs, _) = cond else {
            panic!("{cond:?}")
        };
        assert!(matches!(*lhs, Expr::Binary(BinaryOp::BitAnd, ..)));
    }

    #[test]
    fn rejects_chained_comparison() {
        let err = parse("struct S { a: u8, b: u8 if 1 < a < 3 }").unwrap_err();
        assert!(err.message.contains("chained"), "{err}");
    }

    #[test]
    fn reports_position() {
        let src = "struct S {\n  a: u8,\n  b: ,\n}";
        let err = parse(src).unwrap_err();
        assert!(err.render(src).contains("3:6"), "{}", err.render(src));
    }

    #[test]
    fn contextual_keywords_name_fields() {
        let schema =
            parse("struct Box { size: u32, type: bytes size 4, body: bytes size size - 8 }")
                .unwrap();
        let TypeBody::Struct(s) = &schema.types[0].body else {
            panic!()
        };
        assert_eq!(
            s.fields().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["size", "type", "body"]
        );
    }

    #[test]
    fn scalar_names() {
        assert_eq!(scalar_type("u12"), Some(Type::uint(12)));
        assert_eq!(scalar_type("u12le"), None);
        assert_eq!(scalar_type("u8le"), None);
        assert_eq!(scalar_type("u0"), None);
        assert_eq!(scalar_type("u129"), None);
        assert!(matches!(
            scalar_type("f32be"),
            Some(Type::Float {
                byte_order: Some(ByteOrder::Big),
                ..
            })
        ));
    }
}
