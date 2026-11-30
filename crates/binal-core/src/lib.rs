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

mod codec;
mod compile;
mod decode;
mod encode;
mod error;
mod eval;
mod inspect;
mod io;
mod json;
pub mod parse;
pub mod print;
mod scalar;
pub mod schema;
mod value;

use bytes::Bytes;

pub use compile::{Program, compile};
pub use decode::Object;
pub use error::{Error, ErrorKind, Limits, Phase, SchemaError};
pub use eval::{Host, HostScope};
pub use inspect::{FailedField, InspectedField, Inspection};
pub use parse::parse;
pub use schema::{HostKind, HostPart, SCHEMA_VERSION, Schema};
pub use value::{EnumValue, HostValue, ObjectId, StructValue, Value};

use compile::TypeId;
use schema::ValueKind;

impl Program {
    /// Parse and compile `.binal` source text.
    pub fn from_source(source: &str) -> Result<Program, SchemaError> {
        compile(&parse(source)?)
    }

    /// Compile a schema in its JSON form.
    pub fn from_json(json: &str) -> Result<Program, SchemaError> {
        let schema: Schema = serde_json::from_str(json)
            .map_err(|e| SchemaError::new(format!("invalid schema JSON: {e}")))?;
        compile(&schema)
    }

    /// The type `name`, ready to decode and encode.
    pub fn entry(&self, name: &str) -> Result<Entry<'_>, SchemaError> {
        let id = self.type_id(name).ok_or_else(|| {
            let known: Vec<&str> = self.type_names().collect();
            SchemaError::new(format!(
                "the schema has no type `{name}`; it defines: {}",
                known.join(", ")
            ))
        })?;
        if let compile::Body::Enum(_) = self.types[id].body {
            return Err(SchemaError::new(format!(
                "`{name}` is an enum; decode a struct that contains it"
            )));
        }
        Ok(Entry {
            program: self,
            id,
            args: Vec::new(),
            limits: Limits::default(),
            host: None,
        })
    }
}

/// One type of a program, with the arguments and limits to run it with.
#[derive(Clone)]
pub struct Entry<'p> {
    program: &'p Program,
    id: TypeId,
    args: Vec<Value>,
    limits: Limits,
    host: Option<std::sync::Arc<dyn Host>>,
}

impl std::fmt::Debug for Entry<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry")
            .field("type", &self.program.types[self.id].name)
            .field("args", &self.args)
            .field("limits", &self.limits)
            .field("host", &self.host.is_some())
            .finish()
    }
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
                ValueKind::Any => true,
                // A space is part of the data it is decoded with.
                ValueKind::Space => {
                    return Err(SchemaError::new(format!(
                        "parameter `{}` is an address space, which only a schema can supply; decode a type that contains `{}`",
                        param.name, ty.name
                    )));
                }
            };
            if !ok {
                return Err(SchemaError::new(format!(
                    "argument `{}` must be {:?}, not {}",
                    param.name,
                    param.kind,
                    arg.kind()
                )));
            }
        }
        self.args = args;
        Ok(self)
    }

    /// The host that evaluates the schema's host functions and
    /// conversions, for a schema built by a language binding.
    pub fn with_host(mut self, host: std::sync::Arc<dyn Host>) -> Self {
        self.host = Some(host);
        self
    }

    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// The arguments for the type's parameters.
    pub fn args(&self) -> &[Value] {
        &self.args
    }

    /// The bounds applied to input.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    fn check_args(&self, phase: Phase) -> Result<(), Error> {
        let ty = &self.program.types[self.id];
        if self.args.len() != ty.params.len() {
            return Err(Error::new(
                phase,
                ErrorKind::Unsupported(format!(
                    "type `{}` needs {} argument(s); supply them with `with_args`",
                    ty.name,
                    ty.params.len()
                )),
            ));
        }
        Ok(())
    }

    /// Decode the whole input as one value, with every reference
    /// replaced by its object. Bytes past the end of everything the
    /// value covers are an error. Use [`Entry::open`] to keep shared and
    /// cyclic references, or to read objects only when they are needed.
    pub fn decode(&self, data: impl Into<Bytes>) -> Result<Value, Error> {
        let data = data.into();
        let len = data.len() as u64;
        let (value, consumed) = self.decode_prefix(data)?;
        if consumed != len {
            return Err(Error::new(
                Phase::Decode,
                ErrorKind::Invalid(format!(
                    "{} bytes follow the end of the value",
                    len - consumed
                )),
            )
            .at(consumed));
        }
        Ok(value)
    }

    /// Decode one value from the start of the input, with references
    /// replaced by their objects; returns it and how many bytes the value
    /// and its objects extend over.
    pub fn decode_prefix(&self, data: impl Into<Bytes>) -> Result<(Value, u64), Error> {
        let mut doc = self.read(data, false)?;
        let root = std::mem::replace(&mut doc.root, Value::None);
        let value = doc.decoder.take_expanded(root)?;
        doc.decoder.resolve_all()?;
        Ok((value, doc.decoder.extent()))
    }

    /// Like [`Entry::decode_prefix`], also reporting where each field of
    /// the root struct was read.
    pub fn decode_prefix_spans(
        &self,
        data: impl Into<Bytes>,
    ) -> Result<(Value, u64, Vec<FieldSpan>), Error> {
        let mut doc = self.read(data, false)?;
        let root = std::mem::replace(&mut doc.root, Value::None);
        let value = doc.decoder.take_expanded(root)?;
        doc.decoder.resolve_all()?;
        let spans = doc
            .decoder
            .root_spans
            .iter()
            .map(|(name, start_bit, end_bit)| FieldSpan {
                path: name.to_string(),
                start_bit: *start_bit,
                end_bit: *end_bit,
            })
            .collect();
        Ok((value, doc.decoder.extent(), spans))
    }

    /// Read the root value; the objects its references point to are read
    /// when asked for, through the [`Document`].
    pub fn open(&self, data: impl Into<Bytes>) -> Result<Document<'p>, Error> {
        self.read(data, true)
    }

    /// Read the root value, to be edited and encoded again or only read.
    fn read(&self, data: impl Into<Bytes>, editable: bool) -> Result<Document<'p>, Error> {
        self.check_args(Phase::Decode)?;
        let mut decoder = decode::Decoder::new(self.program, data.into(), self.limits)
            .with_host(self.host.clone());
        decoder.long_varints = editable.then(Default::default);
        let root = decoder.decode_root(self.id, self.args.clone())?;
        Ok(Document { decoder, root })
    }

    /// Decode as much of the input as possible, recording where every
    /// field and object was read and, if decoding fails, which field it
    /// failed on.
    pub fn inspect(&self, data: impl Into<Bytes>) -> Inspection {
        let data = data.into();
        let mut decoder = decode::Decoder::new(self.program, data.clone(), self.limits)
            .with_host(self.host.clone());
        decoder.trace = Some(Box::default());
        let error = self
            .check_args(Phase::Decode)
            .and_then(|()| decoder.decode_root(self.id, self.args.clone()))
            .and_then(|_| decoder.resolve_all())
            .err();
        let trace = decoder.trace.take().expect("set above");
        let spaces = (0..decoder.space_count())
            .map(|i| decoder.space_bytes(i).0.clone())
            .collect();
        Inspection::new(self.program, *trace, spaces, error, |id| {
            let o = decoder.object(id)?;
            Some(format!("<{} at {}>", o.type_name, o.address))
        })
    }

    /// Encode a value. A reference's value is its object, which is
    /// allocated; equal objects of one type in one space are stored once.
    pub fn encode(&self, value: &Value) -> Result<Vec<u8>, Error> {
        self.check_args(Phase::Encode)?;
        let mut encoder =
            encode::Encoder::new(self.program, self.limits).with_host(self.host.clone());
        encoder.encode_root(self.id, self.args.clone(), value)?;
        Ok(encoder.into_bytes())
    }

    /// Encode a value and report where every field landed: each field
    /// written to the output, as its path (`items[2].name`) and its start
    /// and end in bits. The layout comes from the encoding itself, so it
    /// always agrees with the bytes.
    pub fn encode_with_layout(&self, value: &Value) -> Result<(Vec<u8>, Vec<FieldSpan>), Error> {
        self.check_args(Phase::Encode)?;
        let mut encoder =
            encode::Encoder::new(self.program, self.limits).with_host(self.host.clone());
        encoder.layout = Some(Vec::new());
        encoder.encode_root(self.id, self.args.clone(), value)?;
        let spans = encoder
            .layout
            .take()
            .unwrap_or_default()
            .into_iter()
            .map(|(path, start_bit, end_bit)| FieldSpan {
                path,
                start_bit,
                end_bit,
            })
            .collect();
        Ok((encoder.into_bytes(), spans))
    }

    /// Encode a document after editing it.
    ///
    /// Identity is kept: references to one object stay shared, and
    /// cycles stay cycles. So is layout, wherever the edit allows: each
    /// object read from the input goes back to its address in the same
    /// space -- spaces are matched by the value they belong to, not by
    /// position -- unless it grew or now overlaps other data, in which
    /// case it is appended and every reference to it follows. Bytes the
    /// schema does not describe keep their contents, in the input and in
    /// every space, and a compressed space whose contents did not change
    /// keeps its original compressed bytes.
    pub fn encode_document(&self, document: &mut Document<'_>) -> Result<Vec<u8>, Error> {
        self.check_args(Phase::Encode)?;
        document.resolve_all()?;
        let d = &document.decoder;
        let objects = (0..d.object_count())
            .map(|i| {
                d.object(i)
                    .map(|o| (o.value.clone(), (o.space, o.address, o.size)))
            })
            .collect();
        let canonical = (0..d.object_count()).map(|i| d.canonical(i)).collect();
        let spaces = (0..d.space_count())
            .map(|i| (d.space_key(i).clone(), i))
            .collect();
        let contents = (0..d.space_count())
            .map(|i| {
                let (content, stored) = d.space_bytes(i);
                (content.clone(), stored.clone())
            })
            .collect();
        let extents = (0..d.space_count()).map(|i| d.space_extent(i)).collect();
        let positions = d.positions().clone();
        let long_varints = d.long_varints.clone().unwrap_or_default();
        let document_objects = encode::DocumentObjects {
            objects,
            canonical,
            spaces,
            positions,
            contents,
            extents,
            long_varints,
        };
        let mut encoder = encode::Encoder::new(self.program, self.limits)
            .with_host(self.host.clone())
            .with_document(document_objects);
        encoder.encode_root(self.id, self.args.clone(), &document.root)?;
        Ok(encoder.into_bytes())
    }

    /// Encode a value over existing bytes, such as the file it was
    /// decoded from. Bytes the schema does not describe keep their
    /// contents, so an edit preserves data the schema does not model.
    /// Every byte the value does describe is written, and the result is
    /// as long as the longer of `base` and the encoding.
    pub fn encode_over(&self, base: &[u8], value: &Value) -> Result<Vec<u8>, Error> {
        self.check_args(Phase::Encode)?;
        let writer = io::Writer::over(base.to_vec(), self.limits.max_input_size);
        let mut encoder = encode::Encoder::with_writer(self.program, self.limits, writer)
            .with_host(self.host.clone());
        encoder.encode_root(self.id, self.args.clone(), value)?;
        Ok(encoder.into_bytes())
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

/// Where one field landed in an encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSpan {
    pub path: String,
    pub start_bit: u64,
    pub end_bit: u64,
}

/// A decoded input whose references keep their identity.
///
/// The root value holds [`Value::Ref`]s; each names an [`Object`], read
/// the first time it is asked for. References to one object -- the same
/// type and arguments at the same address of the same space -- share it,
/// and references may form cycles.
pub struct Document<'p> {
    decoder: decode::Decoder<'p>,
    root: Value,
}

impl Document<'_> {
    pub fn root(&self) -> &Value {
        &self.root
    }

    /// Replace the root value, to encode an edited document.
    pub fn set_root(&mut self, root: Value) {
        self.root = root;
    }

    /// The object a reference names, read now if it has not been.
    pub fn object(&mut self, id: ObjectId) -> Result<&Object, Error> {
        let canonical = self.object_id(id)?;
        Ok(self.decoder.object(canonical).expect("resolved"))
    }

    /// Replace an object's value, to encode an edited document. Every
    /// reference to the object sees the new value.
    pub fn set_object(&mut self, id: ObjectId, value: Value) -> Result<(), Error> {
        let canonical = self.object_id(id)?;
        self.decoder.set_object_value(canonical, value);
        Ok(())
    }

    /// The object a reference names, as one id for every reference to
    /// it (reading it if needed): two references name the same object
    /// exactly when their identities are equal.
    pub fn identity(&mut self, id: ObjectId) -> Result<ObjectId, Error> {
        self.object_id(id).map(ObjectId)
    }

    /// Whether two references name the same object (reading both).
    pub fn same(&mut self, a: ObjectId, b: ObjectId) -> Result<bool, Error> {
        Ok(self.object_id(a)? == self.object_id(b)?)
    }

    fn object_id(&mut self, id: ObjectId) -> Result<usize, Error> {
        if id.0 >= self.decoder.object_count() {
            return Err(Error::new(
                Phase::Decode,
                ErrorKind::Invalid(format!("@{} is not an object of this document", id.0)),
            ));
        }
        self.decoder.resolve(id.0)
    }

    /// Read every object, including objects only other objects refer to.
    pub fn resolve_all(&mut self) -> Result<(), Error> {
        self.decoder.resolve_all()
    }

    /// The objects read so far, each once.
    pub fn objects(&self) -> impl Iterator<Item = (ObjectId, &Object)> {
        self.decoder.objects().map(|(i, o)| (ObjectId(i), o))
    }

    /// How many bytes of the input the root value and the objects read
    /// so far extend over.
    pub fn extent(&self) -> u64 {
        self.decoder.extent()
    }
}
