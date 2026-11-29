//! Errors: schema errors (compile time) and data errors (decode/encode).

use std::fmt;

use crate::schema::Span;

/// An invalid schema, with the source position when there is one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaError {
    pub message: String,
    pub span: Option<Span>,
}

impl SchemaError {
    pub fn new(message: impl Into<String>) -> Self {
        SchemaError {
            message: message.into(),
            span: None,
        }
    }

    pub fn at(span: Span, message: impl Into<String>) -> Self {
        SchemaError {
            message: message.into(),
            span: Some(span),
        }
    }

    /// The error with its `line:column` and the offending source line.
    pub fn render(&self, source: &str) -> String {
        let Some(span) = self.span else {
            return format!("error: {}", self.message);
        };
        let start = span.start.min(source.len());
        let line_start = source[..start].rfind('\n').map_or(0, |i| i + 1);
        let line_end = source[start..]
            .find('\n')
            .map_or(source.len(), |i| start + i);
        let line_no = source[..start].matches('\n').count() + 1;
        let col = source[line_start..start].chars().count() + 1;
        let width = source[start..span.end.clamp(start, line_end)]
            .chars()
            .count()
            .max(1);
        format!(
            "error: {}\n  --> {line_no}:{col}\n   |\n   | {}\n   | {}{}",
            self.message,
            &source[line_start..line_end],
            " ".repeat(col - 1),
            "^".repeat(width)
        )
    }
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SchemaError {}

/// Which operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Decode,
    Encode,
}

/// Why decoding or encoding failed.
#[derive(Clone, Debug, PartialEq)]
pub enum ErrorKind {
    /// The input ended before the value did. More input may complete it.
    /// `needed` is the size of the read that failed; `available` is what
    /// was left from its start.
    UnexpectedEnd { needed: u64, available: u64 },
    /// A value read or written does not end where its region ends.
    RegionMismatch { expected: u64, actual: u64 },
    /// The data is malformed: a bad boolean byte, invalid text, an
    /// unknown enum value, a missing terminator, a bad position.
    Invalid(String),
    /// A constant or computed field does not hold its required value.
    Mismatch { expected: String, actual: String },
    /// A `where` condition is false.
    CheckFailed(String),
    /// A resource limit was exceeded.
    Limit {
        limit: &'static str,
        max: u64,
        actual: u64,
    },
    /// The value given to the encoder is not of the shape the schema
    /// needs: the wrong kind of value, an unknown field, the wrong
    /// alternative.
    WrongValue(String),
    /// The value given to the encoder has the right shape but breaks a
    /// rule of the layout: it does not fit its width, or disagrees with a
    /// count, size, or terminator.
    Constraint(String),
    /// The schema or value uses something the runtime cannot do here.
    Unsupported(String),
}

/// A decode or encode failure: what went wrong, where in the value
/// (`path`, like `header.sections[3].offset`), and where in the bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub phase: Phase,
    pub kind: ErrorKind,
    pub path: String,
    /// Byte position in the address space, when known.
    pub offset: Option<u64>,
}

impl Error {
    pub(crate) fn new(phase: Phase, kind: ErrorKind) -> Self {
        Error {
            phase,
            kind,
            path: String::new(),
            offset: None,
        }
    }

    pub(crate) fn at(mut self, offset: u64) -> Self {
        self.offset.get_or_insert(offset);
        self
    }

    /// Prefix the path with the name of an enclosing field or index.
    pub(crate) fn within(mut self, segment: &str) -> Self {
        if self.path.is_empty() {
            self.path = segment.to_string();
        } else if self.path.starts_with('[') {
            self.path = format!("{segment}{}", self.path);
        } else {
            self.path = format!("{segment}.{}", self.path);
        }
        self
    }

    /// What went wrong, without the path and offset.
    pub fn reason(&self) -> String {
        match &self.kind {
            ErrorKind::UnexpectedEnd { needed, available } => {
                format!(
                    "input ends too early: {needed} bytes are needed here and {available} remain"
                )
            }
            ErrorKind::RegionMismatch { expected, actual } => {
                format!("the value covers {actual} bytes of its {expected}-byte region")
            }
            ErrorKind::Invalid(message)
            | ErrorKind::WrongValue(message)
            | ErrorKind::Constraint(message) => message.clone(),
            ErrorKind::Mismatch { expected, actual } => {
                format!("expected {expected}, found {actual}")
            }
            ErrorKind::CheckFailed(condition) => format!("check `{condition}` failed"),
            ErrorKind::Limit { limit, max, actual } => {
                format!("{actual} exceeds the limit {limit} = {max}")
            }
            ErrorKind::Unsupported(message) => format!("unsupported: {message}"),
        }
    }

    /// True if more input might let decoding succeed.
    pub fn is_incomplete(&self) -> bool {
        matches!(self.kind, ErrorKind::UnexpectedEnd { .. })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let verb = match self.phase {
            Phase::Decode => "decode",
            Phase::Encode => "encode",
        };
        write!(f, "cannot {verb}")?;
        if !self.path.is_empty() {
            write!(f, " {}", self.path)?;
        }
        if let Some(offset) = self.offset {
            write!(f, " at byte {offset}")?;
        }
        write!(f, ": {}", self.reason())
    }
}

impl std::error::Error for Error {}

/// Bounds applied to untrusted input before anything is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest `bytes`/`str` value, in bytes.
    pub max_field_length: u64,
    /// Most elements in one array.
    pub max_collection_size: u64,
    /// Largest input to decode, and largest encoded output, in bytes.
    pub max_input_size: u64,
    /// Deepest nesting of named types.
    pub max_nesting_depth: u32,
    /// Longest varint encoding, in bytes.
    pub max_varint_bytes: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_field_length: 16 << 20,
            max_collection_size: 1_000_000,
            max_input_size: 1 << 32,
            max_nesting_depth: 512,
            max_varint_bytes: 1024,
        }
    }
}
