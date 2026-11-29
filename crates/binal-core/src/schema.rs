//! The portable schema model.
//!
//! A [`Schema`] is the language-independent definition of a binary
//! format: named types built from a small set of orthogonal parts.
//! Every front end produces one -- the `.binal` text syntax
//! ([`crate::parse`]), the JSON form (`serde`), and language bindings --
//! and the compiler ([`crate::compile`]) turns it into the program the
//! runtime executes. Nothing here is executable; it is plain data that
//! serializes losslessly.
//!
//! The parts, and the one job each has:
//!
//! * [`Type`] says what a value is and how it is laid out: scalars,
//!   `bytes`/`str`, arrays, structs (through [`TypeDef`]), `match`
//!   unions, and [`Frame`]s, which bound any type to a byte region.
//! * [`Field`] places a typed value in a struct: optionally present
//!   (`if`), positioned (`at`), aligned (`align`), computed (`=`), and
//!   checked (`where`).
//! * [`Expr`] is the one expression language used for sizes, counts,
//!   conditions, positions, computed values, and checks.

use serde::{Deserialize, Serialize};

/// The version of the schema format this library reads and writes.
/// A schema states the version it was written in; a reader refuses a
/// version it does not know rather than guess at its meaning.
pub const SCHEMA_VERSION: u32 = 1;

fn current_version() -> u32 {
    SCHEMA_VERSION
}

/// A complete format definition: a list of named types.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Schema {
    /// The schema format version. Absent in JSON means version 1.
    #[serde(default = "current_version")]
    pub version: u32,
    pub types: Vec<TypeDef>,
}

/// A part of a schema that only a language binding can run: a host
/// function or conversion. A schema without any is **portable**: it
/// means the same in every language.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostPart {
    /// The type the part is in.
    pub type_name: String,
    /// The field (or `let`) it is in, empty for a type's own body.
    pub field: String,
    pub kind: HostKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostKind {
    /// `host(n, args...)`: a function the host evaluates.
    Function(u32),
    /// `host(n, storage)`: a value the host converts.
    Conversion(u32),
}

impl std::fmt::Display for HostPart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = match self.kind {
            HostKind::Function(n) => format!("host function {n}"),
            HostKind::Conversion(n) => format!("host conversion {n}"),
        };
        if self.field.is_empty() {
            write!(f, "{}: {what}", self.type_name)
        } else {
            write!(f, "{}.{}: {what}", self.type_name, self.field)
        }
    }
}

impl Schema {
    /// Every host function and conversion, in declaration order.
    pub fn host_parts(&self) -> Vec<HostPart> {
        let mut out = Vec::new();
        for def in &self.types {
            let mut walk = HostWalk {
                type_name: &def.name,
                field: "",
                out: &mut out,
            };
            match &def.body {
                TypeBody::Struct(s) => {
                    for member in &s.members {
                        match member {
                            Member::Field(f) => {
                                walk.field = &f.name;
                                walk.ty(&f.ty);
                                for e in [&f.condition, &f.position, &f.align, &f.value]
                                    .into_iter()
                                    .flatten()
                                    .chain(&f.checks)
                                {
                                    walk.expr(e);
                                }
                            }
                            Member::Let { name, value } => {
                                walk.field = name;
                                walk.expr(value);
                            }
                            Member::ByteOrder(e) | Member::Seek(e) => {
                                walk.field = "";
                                walk.expr(e);
                            }
                            Member::BitOrder(_) => {}
                        }
                    }
                }
                TypeBody::Alias(t) => walk.ty(t),
                TypeBody::Enum(_) => {}
            }
        }
        out
    }

    /// Whether the schema has no host parts, so that it means the same
    /// in every language.
    pub fn is_portable(&self) -> bool {
        self.host_parts().is_empty()
    }

    /// The schema in its JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a schema always serializes")
    }

    /// The type named `name`, if the schema defines one.
    pub fn get(&self, name: &str) -> Option<&TypeDef> {
        self.types.iter().find(|t| t.name == name)
    }
}

/// A named type, optionally taking parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TypeDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<Param>,
    pub body: TypeBody,
    /// Source position, for diagnostics only.
    #[serde(skip)]
    pub span: Span,
}

/// What a named type is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypeBody {
    Struct(Struct),
    Enum(Enum),
    /// Another name for a type expression (`type Word(wide: bool) = ...`).
    Alias(Type),
}

/// A type parameter: a value supplied by the type's user.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub kind: ValueKind,
}

/// The kinds of value a parameter can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueKind {
    Int,
    Bool,
    Bytes,
    Str,
    /// Any value, checked by whoever reads it (a host binding's context).
    Any,
    /// An address space: a `space` field of the caller, or its own
    /// `space` parameter, which `ref(..., in name)` can point into.
    Space,
}

/// A sequence of members decoded in order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Struct {
    pub members: Vec<Member>,
}

impl Struct {
    pub fn fields(&self) -> impl Iterator<Item = &Field> {
        self.members.iter().filter_map(|m| match m {
            Member::Field(f) => Some(f),
            _ => None,
        })
    }
}

/// One entry of a struct body.
// Fields dominate struct bodies, so boxing them would cost an allocation
// per field to save space in the rare other members.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Member {
    Field(Field),
    /// Byte order of the fields that follow, and of the types they
    /// contain, until changed. The expression may read earlier fields.
    ByteOrder(Expr),
    /// Bit order of the bit fields that follow. A change aligns the
    /// position to the next byte boundary.
    BitOrder(BitOrder),
    /// A named value computed from earlier fields: zero bytes, not part
    /// of the decoded value, and readable by later expressions.
    Let {
        name: String,
        value: Expr,
    },
    /// Move the cursor to this absolute position; the fields that
    /// follow are read from there. When encoding, a position that is not
    /// known yet leaves the cursor where it is, and whatever computes
    /// the position is computed from where the data landed.
    Seek(Expr),
}

/// A named, typed value in a struct.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Field {
    /// `_` names an anonymous field: it is not part of the decoded
    /// value and must be computed (`value`) for encoding.
    pub name: String,
    #[serde(rename = "type")]
    pub ty: Type,
    /// Present only when this evaluates to true; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<Expr>,
    /// Absolute position in the address space. A positioned field does
    /// not move the sequential cursor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<Expr>,
    /// Zero bytes inserted before the field to reach a multiple of this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<Expr>,
    /// The field's value is computed: written on encode, verified on decode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Expr>,
    /// Boolean conditions the value must satisfy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<Expr>,
    #[serde(skip)]
    pub span: Span,
}

impl Field {
    pub fn new(name: impl Into<String>, ty: Type) -> Self {
        Field {
            name: name.into(),
            ty,
            condition: None,
            position: None,
            align: None,
            value: None,
            checks: Vec::new(),
            span: Span::default(),
        }
    }

    pub fn is_anonymous(&self) -> bool {
        self.name == "_"
    }
}

/// An integer-backed enumeration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Enum {
    pub repr: IntType,
    /// The representation is a bit field of `repr.bits` bits, read from
    /// the bit stream like `bits(n)`, rather than a byte-aligned integer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub packed: bool,
    /// An open enum accepts values that name no variant; a closed one
    /// rejects them.
    #[serde(default)]
    pub open: bool,
    pub variants: Vec<Variant>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Variant {
    pub name: String,
    pub value: i128,
}

/// A fixed-width integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntType {
    /// Width in bits, 1 to 128. A width that is not a whole number of
    /// bytes is a bit field.
    pub bits: u32,
    pub signed: bool,
    /// Overrides the byte order in effect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_order: Option<ByteOrder>,
}

/// How a value is laid out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Type {
    Int(IntType),
    /// A bit field whose width is computed.
    Bits {
        width: Expr,
        signed: bool,
    },
    Float {
        format: FloatFormat,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        byte_order: Option<ByteOrder>,
    },
    /// One byte, 0 or 1.
    Bool,
    /// One bit, as a boolean.
    Flag,
    VarInt(VarIntKind),
    /// Raw bytes: the rest of the enclosing region unless framed.
    Bytes,
    /// Text: the rest of the enclosing region unless framed.
    Str(Encoding),
    Array {
        element: Box<Type>,
        count: Count,
    },
    /// A reference to a named type, with arguments for its parameters.
    Named {
        name: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        args: Vec<Expr>,
    },
    /// The type is selected by a value.
    Match {
        selector: Expr,
        arms: Vec<Arm>,
    },
    /// The inner type is decoded within a byte region.
    Framed {
        inner: Box<Type>,
        frame: Frame,
    },
    /// The bytes of the enclosing region, passed through `codec` when one
    /// is given, form a new address space in which `inner` is read:
    /// positions and references inside are relative to it.
    Space {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        codec: Option<Codec>,
        inner: Box<Type>,
        /// When given, the space is **gathered**: its bytes are these
        /// pieces, stored elsewhere, concatenated. It occupies no bytes
        /// where it is declared.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gather: Vec<Piece>,
    },
    /// A reference: an integer address of an object stored elsewhere.
    Ref(Box<RefType>),
    /// The first of these types that decodes. Encoding chooses the type
    /// the value says it is (a struct value carries its type's name).
    Either(Vec<Type>),
    /// A value the host (a language binding) converts to and from its
    /// `storage` type: a host object such as a `uuid.UUID`. A schema
    /// with host conversions is not portable.
    Host {
        codec: u32,
        storage: Box<Type>,
    },
}

/// A reference to an object of a named type.
///
/// The `storage` integer holds the object's address relative to `base`,
/// in the current address space or in the space `space` names. Objects
/// are identified by space, address, type, and arguments -- where they
/// are, never what they contain: references to one object share it,
/// equal objects at different addresses stay distinct, and references
/// may form cycles. Objects
/// are read after the structure that refers to them, which is what makes
/// them lazy, and on encoding they are allocated, so their addresses
/// are always computed, never given.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RefType {
    pub storage: IntType,
    pub target: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<Expr>,
    /// Added to the stored integer, scaled by `unit`, to give the address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<Expr>,
    /// The size of what the stored integer counts: a page or block
    /// number addresses `base + number * unit`. Bytes when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Expr>,
    /// The stored integer that means "no object".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null: Option<i128>,
    /// The `space` field or parameter the object lives in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space: Option<String>,
    /// Allocated objects start at a multiple of this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<u64>,
    /// Equal objects allocated through references with this set are
    /// stored once (a string table's deduplication). Without it, every
    /// reference in a plain value is its own object: equal values are
    /// not the same object.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub intern: bool,
}

/// One piece of a gathered space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Piece {
    /// The bytes of an earlier `bytes` field.
    Field(String),
    /// A chain of objects: the reference `field` points to the first,
    /// each contributes its `content` bytes, and its `next` reference
    /// points to the following one (null ends the chain). Encoding fills
    /// the chain in pieces of `chunk` bytes.
    Follow {
        field: String,
        content: String,
        next: String,
        chunk: Expr,
    },
}

/// A reversible transformation of a space's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    /// Raw DEFLATE (RFC 1951).
    Deflate,
    /// zlib (RFC 1950).
    Zlib,
    /// The bytes in reverse order (a register's bit fields stored in a
    /// little-endian integer).
    Reverse,
}

impl Type {
    pub fn named(name: impl Into<String>) -> Type {
        Type::Named {
            name: name.into(),
            args: Vec::new(),
        }
    }

    pub fn uint(bits: u32) -> Type {
        Type::Int(IntType {
            bits,
            signed: false,
            byte_order: None,
        })
    }

    pub fn framed(self, frame: Frame) -> Type {
        Type::Framed {
            inner: Box::new(self),
            frame,
        }
    }
}

/// One `pattern => type` arm of a [`Type::Match`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Arm {
    /// `None` is the default arm (`_`).
    pub pattern: Option<Expr>,
    #[serde(rename = "type")]
    pub ty: Type,
}

/// How a byte region is delimited.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frame {
    /// Exactly this many bytes; the inner value must fill them.
    Size(Expr),
    /// A length prefix of this integer type, then that many bytes.
    Prefix(Box<Type>),
    /// The bytes before the first occurrence of the terminator, which
    /// is consumed. For text, the terminator is matched at code-unit
    /// boundaries.
    Terminated(Vec<u8>),
    /// Exactly `size` bytes; trailing `pad` bytes are stripped on
    /// decode and added on encode. Only for `bytes` and `str`.
    Padded { size: Expr, pad: u8 },
}

/// How many elements an array holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Count {
    /// Exactly this many.
    Exact(Expr),
    /// A count prefix of this integer type, then the elements.
    Prefix(Box<Type>),
    /// Elements until the enclosing region ends.
    Rest,
    /// Elements up to and including the first one for which this is
    /// true; the expression reads the element as `it`.
    Until(Expr),
    /// Elements until one equal to this value, which is consumed but
    /// is not part of the array (and is appended on encode).
    Terminated(Expr),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ByteOrder {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BitOrder {
    /// Most significant bit first.
    Msb,
    /// Least significant bit first.
    Lsb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloatFormat {
    Binary16,
    Bfloat16,
    Binary32,
    Binary64,
}

impl FloatFormat {
    pub fn bits(self) -> u32 {
        match self {
            FloatFormat::Binary16 | FloatFormat::Bfloat16 => 16,
            FloatFormat::Binary32 => 32,
            FloatFormat::Binary64 => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarIntKind {
    /// Unsigned LEB128: 7-bit groups, least significant first.
    Uleb128,
    /// Signed LEB128 (two's complement).
    Sleb128,
    /// 7-bit groups, most significant first (MIDI, ASN.1 tags).
    Vlq,
    /// Zigzag-mapped signed value in unsigned LEB128 (Protocol Buffers
    /// `sint`), bounded to this many bits when set.
    Zigzag { bits: Option<u32> },
    /// SQLite's varint: big-endian 7-bit groups, at most 9 bytes, the
    /// ninth contributing all 8 bits.
    Sqlite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    Utf8,
    Ascii,
    Latin1,
    Utf16le,
    Utf16be,
    Utf32le,
    Utf32be,
}

impl Encoding {
    /// Size in bytes of one code unit.
    pub fn unit(self) -> usize {
        match self {
            Encoding::Utf8 | Encoding::Ascii | Encoding::Latin1 => 1,
            Encoding::Utf16le | Encoding::Utf16be => 2,
            Encoding::Utf32le | Encoding::Utf32be => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Encoding::Utf8 => "utf8",
            Encoding::Ascii => "ascii",
            Encoding::Latin1 => "latin1",
            Encoding::Utf16le => "utf16le",
            Encoding::Utf16be => "utf16be",
            Encoding::Utf32le => "utf32le",
            Encoding::Utf32be => "utf32be",
        }
    }

    pub fn from_name(name: &str) -> Option<Encoding> {
        Some(match name {
            "utf8" => Encoding::Utf8,
            "ascii" => Encoding::Ascii,
            "latin1" => Encoding::Latin1,
            "utf16le" => Encoding::Utf16le,
            "utf16be" => Encoding::Utf16be,
            "utf32le" => Encoding::Utf32le,
            "utf32be" => Encoding::Utf32be,
            _ => return None,
        })
    }
}

/// An expression: pure, typed, and evaluated against the fields
/// decoded (or supplied) so far, the type's parameters, and builtins.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expr {
    Int(i128),
    Bool(bool),
    Bytes(Vec<u8>),
    Str(String),
    ByteOrder(ByteOrder),
    /// A field, parameter, or (inside `until`) the element `it`.
    Name(String),
    /// `Enum.variant`.
    Variant {
        ty: String,
        variant: String,
    },
    Member(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    /// `condition ? then : otherwise`
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(Builtin, Vec<Expr>),
    /// A function the host (a language binding) evaluates with these
    /// arguments, the fields read so far, and the parameters. Not portable.
    Host {
        function: u32,
        args: Vec<Expr>,
    },
    Float(f64),
}

impl Expr {
    pub fn name(name: impl Into<String>) -> Expr {
        Expr::Name(name.into())
    }

    pub fn binary(op: BinaryOp, a: Expr, b: Expr) -> Expr {
        Expr::Binary(op, Box::new(a), Box::new(b))
    }

    pub fn call(builtin: Builtin, args: Vec<Expr>) -> Expr {
        Expr::Call(builtin, args)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// The builtin functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Builtin {
    /// Element count of an array, or byte count of `bytes`.
    Len,
    /// Encoded size in bytes of a field.
    Sizeof,
    /// Absolute position of a field in the address space.
    Offsetof,
    /// The encoded bytes of one or more fields, concatenated.
    Bytesof,
    /// Absolute position where the current struct starts.
    Start,
    /// The cursor's position: where the next member is read or written.
    Here,
    /// Index of the current element, inside an array element's arguments.
    Index,
    /// Total size of the address space being decoded.
    InputSize,
    /// Position of the last occurrence of a byte string in the
    /// address space. Decode only.
    Rfind,
    /// `count` zero bytes.
    Zeros,
    /// zlib/DEFLATE decompression of raw DEFLATE data.
    Inflate,
    /// The number written in ASCII octal digits, as tar stores sizes:
    /// leading spaces and a trailing NUL or space are ignored.
    Octal,
    Crc8,
    Crc16,
    Crc16Modbus,
    Crc32,
    Crc32c,
    Crc64,
    Adler32,
    Min,
    Max,
}

impl Builtin {
    pub const ALL: &'static [(&'static str, Builtin)] = &[
        ("len", Builtin::Len),
        ("sizeof", Builtin::Sizeof),
        ("offsetof", Builtin::Offsetof),
        ("bytesof", Builtin::Bytesof),
        ("start", Builtin::Start),
        ("here", Builtin::Here),
        ("index", Builtin::Index),
        ("input_size", Builtin::InputSize),
        ("rfind", Builtin::Rfind),
        ("zeros", Builtin::Zeros),
        ("inflate", Builtin::Inflate),
        ("octal", Builtin::Octal),
        ("crc8", Builtin::Crc8),
        ("crc16", Builtin::Crc16),
        ("crc16_modbus", Builtin::Crc16Modbus),
        ("crc32", Builtin::Crc32),
        ("crc32c", Builtin::Crc32c),
        ("crc64", Builtin::Crc64),
        ("adler32", Builtin::Adler32),
        ("min", Builtin::Min),
        ("max", Builtin::Max),
    ];

    pub fn from_name(name: &str) -> Option<Builtin> {
        Self::ALL.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
    }

    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, b)| *b == self)
            .map(|(n, _)| *n)
            .unwrap()
    }
}

/// A byte range in schema source text.
///
/// A span is where a definition came from, not part of it: spans never
/// make two schemas unequal, so a parsed schema equals the same schema
/// built in code or read from JSON.
#[derive(Clone, Copy, Debug, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl PartialEq for Span {
    fn eq(&self, _: &Span) -> bool {
        true
    }
}

impl Eq for Span {}

struct HostWalk<'a> {
    type_name: &'a str,
    field: &'a str,
    out: &'a mut Vec<HostPart>,
}

impl HostWalk<'_> {
    fn part(&mut self, kind: HostKind) {
        self.out.push(HostPart {
            type_name: self.type_name.to_string(),
            field: self.field.to_string(),
            kind,
        });
    }

    fn ty(&mut self, t: &Type) {
        match t {
            Type::Int(_)
            | Type::Float { .. }
            | Type::Bool
            | Type::Flag
            | Type::VarInt(_)
            | Type::Bytes
            | Type::Str(_) => {}
            Type::Bits { width, .. } => self.expr(width),
            Type::Array { element, count } => {
                self.ty(element);
                match count {
                    Count::Exact(e) | Count::Until(e) | Count::Terminated(e) => self.expr(e),
                    Count::Prefix(p) => self.ty(p),
                    Count::Rest => {}
                }
            }
            Type::Named { args, .. } => args.iter().for_each(|a| self.expr(a)),
            Type::Match { selector, arms } => {
                self.expr(selector);
                for arm in arms {
                    if let Some(p) = &arm.pattern {
                        self.expr(p);
                    }
                    self.ty(&arm.ty);
                }
            }
            Type::Framed { inner, frame } => {
                self.ty(inner);
                match frame {
                    Frame::Size(e) | Frame::Padded { size: e, .. } => self.expr(e),
                    Frame::Prefix(p) => self.ty(p),
                    Frame::Terminated(_) => {}
                }
            }
            Type::Space { inner, gather, .. } => {
                self.ty(inner);
                for piece in gather {
                    if let Piece::Follow { chunk, .. } = piece {
                        self.expr(chunk);
                    }
                }
            }
            Type::Ref(r) => {
                r.args.iter().for_each(|a| self.expr(a));
                for e in [&r.base, &r.unit].into_iter().flatten() {
                    self.expr(e);
                }
            }
            Type::Either(types) => types.iter().for_each(|t| self.ty(t)),
            Type::Host { codec, storage } => {
                self.part(HostKind::Conversion(*codec));
                self.ty(storage);
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::Host { function, args } => {
                self.part(HostKind::Function(*function));
                args.iter().for_each(|a| self.expr(a));
            }
            Expr::Member(base, _) | Expr::Unary(_, base) => self.expr(base),
            Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                self.expr(a);
                self.expr(b);
            }
            Expr::Cond(a, b, c) => {
                self.expr(a);
                self.expr(b);
                self.expr(c);
            }
            Expr::Call(_, args) => args.iter().for_each(|a| self.expr(a)),
            _ => {}
        }
    }
}
