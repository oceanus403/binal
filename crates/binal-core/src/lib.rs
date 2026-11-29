//! Binal: declarative binary formats, compiled once, run anywhere.
//!
//! A format is a [`Schema`] -- written in the `.binal` text syntax,
//! read from JSON, or built by a language binding -- compiled to a
//! [`Program`], which decodes bytes to [`Value`]s and encodes them back:
//!
//! ```
//! use binal_core::{Program, Value, StructValue};
//!
//! let program = Program::from_source(r#"
//!     struct Packet {
//!         byte_order big,
//!         version: u8,
//!         length: u16 = sizeof(payload),
//!         payload: bytes size length,
//!     }
//! "#).unwrap();
//! let packet = program.entry("Packet").unwrap();
//!
//! let value = Value::from(StructValue::new().with("version", 1).with("payload", Value::bytes(&b"hi"[..])));
//! let bytes = packet.encode(&value).unwrap();
//! assert_eq!(bytes, b"\x01\x00\x02hi");
//!
//! let decoded = packet.decode(bytes).unwrap();
//! assert_eq!(decoded.get("length"), Some(&Value::Int(2)));
//! ```

mod compile;
mod decode;
mod encode;
mod error;
mod eval;
mod io;
mod json;
pub mod parse;
pub mod print;
mod scalar;
pub mod schema;
mod value;

use bytes::Bytes;

pub use compile::{Program, compile};
pub use error::{Error, ErrorKind, Limits, Phase, SchemaError};
pub use parse::parse;
pub use schema::Schema;
pub use value::{EnumValue, StructValue, Value};

use compile::TypeId;
use schema::ValueKind;

impl Program {
    /// Parse and compile `.binal` source text.
    pub fn from_source(source: &str) -> Result<Program, SchemaError> {
        compile(&parse(source)?)
    }

    /// Compile a schema in its JSON form.
    pub fn from_json(json: &str) -> Result<Program, SchemaError> {
        let schema: Schema = serde_json::from_str(json).map_err(|e| SchemaError::new(format!("invalid schema JSON: {e}")))?;
        compile(&schema)
    }

    /// The type `name`, ready to decode and encode.
    pub fn entry(&self, name: &str) -> Result<Entry<'_>, SchemaError> {
        let id = self.type_id(name).ok_or_else(|| {
            let known: Vec<&str> = self.type_names().collect();
            SchemaError::new(format!("the schema has no type `{name}`; it defines: {}", known.join(", ")))
        })?;
        if let compile::Body::Enum(_) = self.types[id].body {
            return Err(SchemaError::new(format!("`{name}` is an enum; decode a struct that contains it")));
        }
        Ok(Entry {
            program: self,
            id,
            args: Vec::new(),
            limits: Limits::default(),
        })
    }
}

/// One type of a program, with the arguments and limits to run it with.
#[derive(Clone, Debug)]
pub struct Entry<'p> {
    program: &'p Program,
    id: TypeId,
    args: Vec<Value>,
    limits: Limits,
}

impl<'p> Entry<'p> {
    /// Supply the type's parameters, in declaration order.
    pub fn with_args(mut self, args: Vec<Value>) -> Result<Self, SchemaError> {
        let ty = &self.program.types[self.id];
        if args.len() != ty.params.len() {
            return Err(SchemaError::new(format!(
                "type `{}` takes {} argument(s), {} given",
                ty.name,
                ty.params.len(),
                args.len()
            )));
        }
        for (param, arg) in ty.params.iter().zip(&args) {
            let ok = match param.kind {
                ValueKind::Int => matches!(arg, Value::Int(_) | Value::BigInt(_)),
                ValueKind::Bool => matches!(arg, Value::Bool(_)),
                ValueKind::Bytes => matches!(arg, Value::Bytes(_)),
                ValueKind::Str => matches!(arg, Value::Str(_)),
            };
            if !ok {
                return Err(SchemaError::new(format!("argument `{}` must be {:?}, not {}", param.name, param.kind, arg.kind())));
            }
        }
        self.args = args;
        Ok(self)
    }

    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    fn check_args(&self, phase: Phase) -> Result<(), Error> {
        let ty = &self.program.types[self.id];
        if self.args.len() != ty.params.len() {
            return Err(Error::new(
                phase,
                ErrorKind::Unsupported(format!("type `{}` needs {} argument(s); supply them with `with_args`", ty.name, ty.params.len())),
            ));
        }
        Ok(())
    }

    /// Decode the whole input as one value. Bytes no field covers past
    /// the end of the value are an error.
    pub fn decode(&self, data: impl Into<Bytes>) -> Result<Value, Error> {
        let data = data.into();
        let len = data.len() as u64;
        let (value, consumed) = self.decode_prefix(data)?;
        if consumed != len {
            return Err(Error::new(
                Phase::Decode,
                ErrorKind::Invalid(format!("{} bytes follow the end of the value", len - consumed)),
            )
            .at(consumed));
        }
        Ok(value)
    }

    /// Decode one value from the start of the input; returns it and
    /// how many bytes it extends over (including positioned data).
    pub fn decode_prefix(&self, data: impl Into<Bytes>) -> Result<(Value, u64), Error> {
        self.check_args(Phase::Decode)?;
        let data = data.into();
        let mut reader = io::Reader::new(data.len() as u64);
        let mut decoder = decode::Decoder::new(self.program, data, self.limits);
        let value = decoder.decode_root(self.id, self.args.clone(), &mut reader)?;
        Ok((value, decoder.extent))
    }

    /// Encode a value.
    pub fn encode(&self, value: &Value) -> Result<Vec<u8>, Error> {
        self.check_args(Phase::Encode)?;
        let mut encoder = encode::Encoder::new(self.program, self.limits);
        encoder.encode_root(self.id, self.args.clone(), value)?;
        Ok(encoder.w.into_bytes())
    }

    /// Encode a value over existing bytes, such as the file it was
    /// decoded from. Bytes the schema does not describe keep their
    /// contents, so an edit preserves data the schema does not model.
    /// Every byte the value does describe is written, and the result is
    /// as long as the longer of `base` and the encoding.
    pub fn encode_over(&self, base: &[u8], value: &Value) -> Result<Vec<u8>, Error> {
        self.check_args(Phase::Encode)?;
        let writer = io::Writer::over(base.to_vec(), self.limits.max_input_size);
        let mut encoder = encode::Encoder::with_writer(self.program, self.limits, writer);
        encoder.encode_root(self.id, self.args.clone(), value)?;
        Ok(encoder.w.into_bytes())
    }

    /// The encoded size in bytes, if every value of this type has the same size.
    pub fn fixed_size(&self) -> Option<u64> {
        let node = compile::Node::Type {
            id: self.id,
            args: Vec::new(),
        };
        self.program.fixed_bits(&node).map(|b| b.div_ceil(8))
    }
}
