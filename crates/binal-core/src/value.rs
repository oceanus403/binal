//! Decoded values, and the values given to the encoder.

use std::fmt;
use std::sync::Arc;

use crate::decode::{STACK_GROWTH, STACK_RED_ZONE};

use bytes::Bytes;
use num_bigint::BigInt;

/// A value of any schema type.
///
/// Integers are `Int` whenever they fit an `i128` and `BigInt`
/// otherwise (an unsigned 128-bit value above `i128::MAX`, or a wide
/// varint); the two never overlap, so equal integers compare equal.
///
/// A value is 48 bytes: structs and enums are boxed and text is shared,
/// so no payload is larger than decoded bytes, which share the input.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i128),
    BigInt(Arc<BigInt>),
    Float(f64),
    Bool(bool),
    /// Bytes share the input buffer when decoded: no copy is made.
    Bytes(Bytes),
    Str(Arc<str>),
    /// Elements are shared: cloning an array does not copy them.
    Array(Arc<[Value]>),
    Struct(Box<StructValue>),
    Enum(Box<EnumValue>),
    /// A reference to an object of a [`crate::Document`].
    Ref(ObjectId),
    /// An object of the host language, produced by a host conversion.
    Host(HostValue),
    /// The value of a conditional field that is absent, or a null reference.
    None,
}

/// An opaque host-language object. Two host values are equal when they
/// are the same object.
#[derive(Clone)]
pub struct HostValue(pub Arc<dyn std::any::Any + Send + Sync>);

impl PartialEq for HostValue {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for HostValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HostValue")
    }
}

/// Identifies an object of a [`crate::Document`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjectId(pub usize);

impl Value {
    /// An integer, normalized to `Int` when it fits.
    pub fn from_bigint(v: BigInt) -> Value {
        match i128::try_from(&v) {
            Ok(small) => Value::Int(small),
            Err(_) => Value::BigInt(Arc::new(v)),
        }
    }

    pub fn bytes(data: impl Into<Bytes>) -> Value {
        Value::Bytes(data.into())
    }

    pub fn str(text: impl Into<Arc<str>>) -> Value {
        Value::Str(text.into())
    }

    /// The integer value of an `Int`, or of an `Enum`'s raw value.
    pub fn as_int(&self) -> Option<i128> {
        match self {
            Value::Int(v) => Some(*v),
            Value::Enum(e) => Some(e.value),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_struct(&self) -> Option<&StructValue> {
        match self {
            Value::Struct(s) => Some(s),
            _ => None,
        }
    }

    /// The field `name` of a struct value.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.as_struct().and_then(|s| s.get(name))
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Value::None)
    }

    /// A short description of the value's kind, for error messages.
    pub fn kind(&self) -> &'static str {
        match self {
            Value::Int(_) | Value::BigInt(_) => "an integer",
            Value::Float(_) => "a float",
            Value::Bool(_) => "a boolean",
            Value::Bytes(_) => "bytes",
            Value::Str(_) => "a string",
            Value::Array(_) => "an array",
            Value::Struct(_) => "a struct",
            Value::Enum(_) => "an enum value",
            Value::Ref(_) => "a reference",
            Value::Host(_) => "a host object",
            Value::None => "an absent value",
        }
    }
}

impl From<i128> for Value {
    fn from(v: i128) -> Value {
        Value::Int(v)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Value {
        Value::Int(v.into())
    }
}

impl From<u64> for Value {
    fn from(v: u64) -> Value {
        Value::Int(v.into())
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Value {
        Value::Int(v.into())
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Value {
        Value::Bool(v)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Value {
        Value::Float(v)
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Value {
        Value::Str(v.into())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Value {
        Value::Str(v.into())
    }
}

impl From<Vec<Value>> for Value {
    fn from(v: Vec<Value>) -> Value {
        Value::Array(v.into())
    }
}

impl From<Box<StructValue>> for Value {
    fn from(v: Box<StructValue>) -> Value {
        Value::Struct(v)
    }
}

impl From<StructValue> for Value {
    fn from(v: StructValue) -> Value {
        Value::Struct(Box::new(v))
    }
}

/// A struct's fields by name, in declaration order.
type Fields = Vec<(Arc<str>, Value)>;

/// Where a struct's fields are. A struct is built with its own, and its
/// first clone copies them into shared ones that later clones share, so
/// cloning at every level of a nested value copies each struct once.
#[derive(Debug)]
enum Store {
    Own(Fields),
    Shared(Arc<Fields>),
}

impl Default for Store {
    fn default() -> Self {
        Store::Own(Vec::new())
    }
}

impl Store {
    fn get(&self) -> &Fields {
        match self {
            Store::Own(fields) => fields,
            Store::Shared(fields) => fields,
        }
    }

    fn get_mut(&mut self) -> &mut Fields {
        match self {
            Store::Own(fields) => fields,
            Store::Shared(fields) => Arc::make_mut(fields),
        }
    }
}

/// The fields of a struct, in declaration order, and the name of its type.
///
/// Anonymous (`_`) fields are not included. Field names are shared
/// with the compiled program, so decoding a struct allocates no names.
/// The type name is where the value came from (or, given to the
/// encoder, which alternative of an `either` it is); like a source
/// position, it does not take part in equality.
#[derive(Debug, Default)]
pub struct StructValue {
    fields: Store,
    ty: Option<Arc<str>>,
}

// Cloning, comparing, and dropping recurse once per level of nesting, which input
// decides: they grow the stack, as the decoder and encoder do.
impl Clone for StructValue {
    fn clone(&self) -> Self {
        let fields = match &self.fields {
            Store::Own(fields) => {
                stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || Arc::new(fields.clone()))
            }
            Store::Shared(fields) => fields.clone(),
        };
        StructValue {
            fields: Store::Shared(fields),
            ty: self.ty.clone(),
        }
    }
}

impl Drop for StructValue {
    fn drop(&mut self) {
        let fields = std::mem::take(&mut self.fields);
        stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || drop(fields));
    }
}

impl PartialEq for StructValue {
    fn eq(&self, other: &Self) -> bool {
        stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
            self.fields.get() == other.fields.get()
        })
    }
}

impl StructValue {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_capacity(n: usize) -> Self {
        StructValue {
            fields: Store::Own(Vec::with_capacity(n)),
            ty: None,
        }
    }

    /// A struct value of the named type.
    pub fn of_type(name: &str) -> Self {
        StructValue {
            fields: Store::default(),
            ty: Some(name.into()),
        }
    }

    /// The name of the struct's type, when it is known.
    pub fn type_name(&self) -> Option<&str> {
        self.ty.as_deref()
    }

    pub(crate) fn set_type(&mut self, name: Arc<str>) {
        self.ty = Some(name);
    }

    /// Add a field, builder style.
    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.insert(name, value);
        self
    }

    /// Set a field, replacing any value it had.
    pub fn insert(&mut self, name: &str, value: impl Into<Value>) {
        let value = value.into();
        let fields = self.fields.get_mut();
        match fields.iter_mut().find(|(n, _)| &**n == name) {
            Some(slot) => slot.1 = value,
            None => fields.push((name.into(), value)),
        }
    }

    pub(crate) fn push(&mut self, name: Arc<str>, value: Value) {
        self.fields.get_mut().push((name, value));
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.fields
            .get()
            .iter()
            .find(|(n, _)| &**n == name)
            .map(|(_, v)| v)
    }

    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut Value> {
        self.fields.get_mut().iter_mut().map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.fields.get().iter().map(|(n, v)| (&**n, v))
    }

    pub fn len(&self) -> usize {
        self.fields.get().len()
    }

    pub fn is_empty(&self) -> bool {
        self.fields.get().is_empty()
    }
}

/// A value of an enum type.
#[derive(Clone, Debug)]
pub struct EnumValue {
    pub value: i128,
    /// The variant name, or `None` for a value of an open enum that
    /// names no variant.
    pub variant: Option<Arc<str>>,
    /// The enum's name, when the value was decoded. Like a struct's type
    /// name, it does not take part in equality.
    pub ty: Option<Arc<str>>,
}

impl PartialEq for EnumValue {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.variant == other.variant
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(v) => write!(f, "{v}"),
            Value::BigInt(v) => write!(f, "{v}"),
            Value::Float(v) => write!(f, "{v:?}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Bytes(b) => {
                f.write_str("b\"")?;
                for &byte in b.iter().take(32) {
                    if byte.is_ascii_graphic() && byte != b'"' && byte != b'\\' {
                        write!(f, "{}", byte as char)?;
                    } else {
                        write!(f, "\\x{byte:02x}")?;
                    }
                }
                if b.len() > 32 {
                    write!(f, "...({} bytes)", b.len())?;
                }
                f.write_str("\"")
            }
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Array(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().take(8).enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{item}")?;
                }
                if items.len() > 8 {
                    write!(f, ", ...({} items)", items.len())?;
                }
                f.write_str("]")
            }
            Value::Struct(s) => stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
                f.write_str("{")?;
                for (i, (name, value)) in s.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{name}: {value}")?;
                }
                f.write_str("}")
            }),
            Value::Enum(e) => match &e.variant {
                Some(name) => write!(f, "{name}"),
                None => write!(f, "{}", e.value),
            },
            Value::Ref(id) => write!(f, "@{}", id.0),
            Value::Host(_) => f.write_str("<host object>"),
            Value::None => f.write_str("none"),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_value_is_48_bytes() {
        assert_eq!(std::mem::size_of::<super::Value>(), 48);
    }

    #[test]
    fn changing_a_clone_of_a_struct_leaves_the_original() {
        let original = super::StructValue::new().with("a", 1);
        let shared = original.clone();
        let mut copy = shared.clone();
        copy.insert("a", 2);
        assert_eq!(original.get("a"), Some(&super::Value::Int(1)));
        assert_eq!(shared.get("a"), Some(&super::Value::Int(1)));
        assert_eq!(copy.get("a"), Some(&super::Value::Int(2)));
    }
}
