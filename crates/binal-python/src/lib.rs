//! `binal._native`: the binal runtime for Python.
//!
//! `Format` compiles a schema and runs it. Values cross the boundary in
//! their natural Python form, converted directly -- no intermediate
//! dicts for model instances:
//!
//! | schema value | Python                                              |
//! |--------------|-----------------------------------------------------|
//! | integer      | `int` (any size)                                    |
//! | float        | `float`                                             |
//! | bool / flag  | `bool`                                              |
//! | bytes        | `bytes` (any buffer is accepted to encode)          |
//! | str          | `str`                                               |
//! | array        | `list`                                              |
//! | struct       | an instance of the class bound to its type, else `dict` |
//! | enum value   | a member of the class bound to its enum, else its name (`str`), or `int` if unnamed |
//! | host object  | the Python object itself (tuples are host objects)  |
//! | absent       | `None`                                              |
//!
//! A schema built by the Python front end may use host functions and
//! conversions; `Format.from_json(..., host=...)` supplies the object
//! that evaluates them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use binal_core::{
    Entry, Error, ErrorKind, Host, HostKind, HostScope, HostValue, Limits, ObjectId, Phase,
    Program, SchemaError, StructValue, Value,
};
use num_bigint::BigInt;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyMemoryView, PyString, PyTuple,
    PyType,
};

/// Python classes bound to schema types.
#[derive(Default)]
struct Bindings {
    /// Struct and enum type name to class.
    classes: HashMap<String, Py<PyAny>>,
    /// Model class (by identity) to its type name and field names.
    models: HashMap<usize, (String, Vec<Py<PyString>>)>,
    /// Enum class (by identity) to its enum type name.
    enums: HashMap<usize, Arc<str>>,
}

/// The error to raise for `e`: the host's own binal error if it raised
/// one; otherwise the runtime's, caused by whatever the host raised.
fn fail_with(py: Python<'_>, host: Option<&Arc<PyHost>>, e: &Error) -> PyErr {
    match host.and_then(|h| h.take_raised()) {
        Some((raised, true)) => raised,
        Some((raised, false)) => {
            let err = data_error(py, e);
            err.set_cause(py, Some(raised));
            err
        }
        None => data_error(py, e),
    }
}

/// Where a field was written: (path, start bit, end bit).
type Span = (String, u64, u64);

/// A compiled binary format.
#[pyclass(frozen, module = "binal")]
struct Format {
    program: Arc<Program>,
    bindings: Arc<Bindings>,
    host: Option<Arc<PyHost>>,
}

fn errors_module(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    MODULE
        .get_or_try_init(py, || Ok(py.import("binal.errors")?.unbind()))
        .map(|m| m.bind(py))
}

fn enum_type(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
    static ENUM: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    ENUM.get_or_try_init(py, || {
        Ok(py
            .import("enum")?
            .getattr("Enum")?
            .cast_into::<PyType>()?
            .unbind())
    })
    .map(|t| t.bind(py))
}

fn flag_type(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
    static FLAG: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    FLAG.get_or_try_init(py, || {
        Ok(py
            .import("enum")?
            .getattr("Flag")?
            .cast_into::<PyType>()?
            .unbind())
    })
    .map(|t| t.bind(py))
}

fn object_new(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static NEW: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    NEW.get_or_try_init(py, || {
        Ok(py
            .import("builtins")?
            .getattr("object")?
            .getattr("__new__")?
            .unbind())
    })
    .map(|f| f.bind(py))
}

fn schema_error(py: Python<'_>, e: &SchemaError, source: Option<&str>) -> PyErr {
    let message = match source {
        Some(src) => e.render(src),
        None => e.message.clone(),
    };
    match errors_module(py)
        .and_then(|m| m.getattr("SchemaError"))
        .and_then(|cls| cls.call1((message,)))
    {
        Ok(exc) => PyErr::from_value(exc),
        Err(err) => err,
    }
}

/// A short, stable name for the kind of failure: `DecodeError.reason`.
fn reason(kind: &ErrorKind) -> &'static str {
    match kind {
        ErrorKind::UnexpectedEnd { .. } => "Unexpected end of input",
        ErrorKind::RegionMismatch { .. } => "Region not filled",
        ErrorKind::Invalid(_) => "Invalid data",
        ErrorKind::Mismatch { .. } => "Value mismatch",
        ErrorKind::CheckFailed(_) => "Check failed",
        ErrorKind::Limit { .. } => "Limit exceeded",
        ErrorKind::WrongValue(_) => "Invalid value",
        ErrorKind::Constraint(_) => "Constraint violated",
        ErrorKind::Unsupported(_) => "Unsupported",
    }
}

/// The parts of an inspection: fields, gaps, layout, error, explanation.
type Inspected<'py> = (
    Vec<Bound<'py, PyTuple>>,
    Vec<(usize, u64, u64)>,
    String,
    Option<PyErr>,
    Option<String>,
);

fn data_error(py: Python<'_>, e: &Error) -> PyErr {
    let result = (|| -> PyResult<Bound<'_, PyAny>> {
        let module = errors_module(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("path", &e.path)?;
        kwargs.set_item("offset", e.offset)?;
        match &e.kind {
            ErrorKind::Mismatch { expected, actual } => {
                // A number stays a number for the caller to compare.
                let number = |text: &str| -> PyResult<Bound<'_, PyAny>> {
                    Ok(match text.parse::<i128>() {
                        Ok(n) => n.into_pyobject(py)?.into_any(),
                        Err(_) => PyString::new(py, text).into_any(),
                    })
                };
                kwargs.set_item("expected", number(expected)?)?;
                kwargs.set_item("received", number(actual)?)?;
            }
            ErrorKind::Limit { max, actual, .. } => {
                kwargs.set_item("expected", format!("at most {max}"))?;
                kwargs.set_item("received", actual)?;
            }
            _ => {}
        }
        let class = match (e.phase, &e.kind) {
            (Phase::Decode, _) => {
                kwargs.set_item("reason", reason(&e.kind))?;
                kwargs.set_item("is_incomplete", e.is_incomplete())?;
                if let ErrorKind::UnexpectedEnd { needed, available } = e.kind {
                    kwargs.set_item("claimed", needed)?;
                    kwargs.set_item("available", available)?;
                }
                "DecodeError"
            }
            // The value does not fit the schema: it is invalid.
            // The value has the right shape but breaks a rule: invalid.
            (
                Phase::Encode,
                ErrorKind::Constraint(_)
                | ErrorKind::RegionMismatch { .. }
                | ErrorKind::Mismatch { .. }
                | ErrorKind::CheckFailed(_),
            ) => "ValidationError",
            // The wrong shape of value, or a failed conversion: it cannot
            // be encoded.
            (Phase::Encode, _) => "EncodeError",
        };
        let message = match &e.kind {
            // Name the limit as `binal.Limits` does.
            ErrorKind::Limit { limit, max, actual } => {
                let name = if *limit == "max_input_size" {
                    "max_model_size"
                } else {
                    limit
                };
                format!("{actual} exceeds the limit {name} = {max}")
            }
            _ => e.reason(),
        };
        module.getattr(class)?.call((message,), Some(&kwargs))
    })();
    match result {
        Ok(exc) => PyErr::from_value(exc),
        Err(err) => err,
    }
}

fn to_python<'py>(py: Python<'py>, v: &Value, b: &Bindings) -> PyResult<Bound<'py, PyAny>> {
    to_python_in(py, v, b, Refs::Refused)
}

/// A value as Python for a host function or conversion: a reference
/// there is an opaque placeholder, as the host cannot follow it.
fn to_host_python<'py>(py: Python<'py>, v: &Value, b: &Bindings) -> PyResult<Bound<'py, PyAny>> {
    to_python_in(py, v, b, Refs::Opaque)
}

/// What a reference becomes in Python.
#[derive(Clone, Copy)]
enum Refs<'a> {
    /// An error: plain decoding expands every reference.
    Refused,
    /// A [`Reference`] handle into this document.
    Handles(&'a Py<Document>),
    /// An [`UnreadReference`] placeholder.
    Opaque,
}

/// A value as Python: within a document, references become
/// [`Reference`] handles to its objects.
fn to_python_in<'py>(
    py: Python<'py>,
    v: &Value,
    b: &Bindings,
    refs: Refs<'_>,
) -> PyResult<Bound<'py, PyAny>> {
    stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
        to_python_at(py, v, b, refs)
    })
}

fn to_python_at<'py>(
    py: Python<'py>,
    v: &Value,
    b: &Bindings,
    refs: Refs<'_>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Int(i) => int_to_python(py, *i)?,
        // Beyond 128 bits: through decimal text, which `int` parses exactly.
        Value::BigInt(n) => py.get_type::<PyInt>().call1((n.to_string(),))?,
        Value::Float(f) => PyFloat::new(py, *f).into_any(),
        Value::Bool(x) => PyBool::new(py, *x).to_owned().into_any(),
        Value::Bytes(x) => PyBytes::new(py, x).into_any(),
        Value::Str(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => PyList::new(
            py,
            items
                .iter()
                .map(|item| to_python_in(py, item, b, refs))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Value::Struct(s) => match s.type_name().and_then(|t| b.classes.get(t)) {
            Some(cls) => {
                let cls = cls.bind(py);
                let obj = object_new(py)?.call1((cls,))?;
                let dict = obj
                    .getattr(pyo3::intern!(py, "__dict__"))?
                    .cast_into::<PyDict>()?;
                // The model's field names, already Python strings: an array
                // of records does not create its names again per element.
                let keys = b
                    .models
                    .get(&(cls.as_ptr() as usize))
                    .map_or(&[][..], |(_, keys)| &keys[..]);
                let mut next = 0;
                for (name, value) in s.iter() {
                    let value = to_python_in(py, value, b, refs)?;
                    let at = (next..keys.len())
                        .chain(0..next)
                        .find(|&i| keys[i].bind(py).to_str().is_ok_and(|k| k == name));
                    match at {
                        Some(i) => {
                            dict.set_item(keys[i].bind(py), value)?;
                            next = i + 1;
                        }
                        None => dict.set_item(name, value)?,
                    }
                }
                obj
            }
            None => {
                let dict = PyDict::new(py);
                for (name, value) in s.iter() {
                    dict.set_item(name, to_python_in(py, value, b, refs)?)?;
                }
                dict.into_any()
            }
        },
        Value::Enum(e) => match (e.ty.as_deref().and_then(|t| b.classes.get(t)), &e.variant) {
            (Some(cls), Some(_)) => cls.bind(py).call1((e.value,))?,
            // A flag combination names no single variant but is a member.
            (Some(cls), None)
                if cls.bind(py).cast::<PyType>().is_ok_and(|t| {
                    t.is_subclass(flag_type(py).expect("enum.Flag"))
                        .unwrap_or(false)
                }) =>
            {
                cls.bind(py).call1((e.value,))?
            }
            (None, Some(name)) => PyString::new(py, name).into_any(),
            // A value that names no variant of an open enum stays an int.
            (_, None) => int_to_python(py, e.value)?,
        },
        Value::Host(h) => match h.0.downcast_ref::<Py<PyAny>>() {
            Some(obj) => obj.bind(py).clone(),
            None => return Err(PyTypeError::new_err("a host value from another binding")),
        },
        // `decode` replaces references by their objects; a document
        // keeps them, as handles.
        Value::Ref(id) => match refs {
            Refs::Handles(doc) => Bound::new(
                py,
                Reference {
                    doc: doc.clone_ref(py),
                    id: id.0,
                },
            )?
            .into_any(),
            Refs::Opaque => Bound::new(py, UnreadReference { id: id.0 })?.into_any(),
            Refs::Refused => {
                return Err(PyTypeError::new_err(format!(
                    "unexpected reference @{} outside a document",
                    id.0
                )));
            }
        },
        Value::None => py.None().into_bound(py),
    })
}

fn host(obj: &Bound<'_, PyAny>) -> Value {
    Value::Host(HostValue(Arc::new(obj.clone().unbind())))
}

/// A Python `int`. Machine-word values take the direct conversion; the
/// 128-bit one goes through a byte array.
fn int_to_python(py: Python<'_>, i: i128) -> PyResult<Bound<'_, PyAny>> {
    Ok(match i64::try_from(i) {
        Ok(small) => small.into_pyobject(py)?.into_any(),
        Err(_) => i.into_pyobject(py)?.into_any(),
    })
}

/// A Python `int` as a value (`obj` is an `int`).
fn int_from_python(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if let Ok(small) = obj.extract::<i64>() {
        return Ok(Value::Int(small as i128));
    }
    Ok(match obj.extract::<i128>() {
        Ok(i) => Value::Int(i),
        Err(_) => {
            let text = obj.str()?;
            Value::from_bigint(
                text.to_str()?
                    .parse::<BigInt>()
                    .map_err(|e| PyTypeError::new_err(e.to_string()))?,
            )
        }
    })
}

/// Below this much free stack, a conversion continues on a new segment
/// of `STACK_GROWTH` bytes.
const STACK_RED_ZONE: usize = 128 * 1024;
const STACK_GROWTH: usize = 4 * 1024 * 1024;

fn from_python(obj: &Bound<'_, PyAny>, b: &Bindings) -> PyResult<Value> {
    from_python_in(obj, b, None)
}

thread_local! {
    /// The containers being converted, innermost last.
    static CONVERTING: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A container being converted to a value, for the time it is.
struct Visit(usize);

impl Visit {
    fn enter(obj: &Bound<'_, PyAny>) -> PyResult<Visit> {
        let id = obj.as_ptr() as usize;
        CONVERTING.with(|c| {
            let mut c = c.borrow_mut();
            if c.contains(&id) {
                let message = format!(
                    "a {} contains itself, so it has no value to encode; \
                     open a document to keep cyclic references",
                    obj.get_type()
                        .name()
                        .map(|n| n.to_string())
                        .unwrap_or_default()
                );
                let error = errors_module(obj.py())?
                    .getattr("EncodeError")?
                    .call1((message,))?;
                return Err(PyErr::from_value(error));
            }
            c.push(id);
            Ok(Visit(id))
        })
    }
}

impl Drop for Visit {
    fn drop(&mut self) {
        CONVERTING.with(|c| {
            let mut c = c.borrow_mut();
            debug_assert_eq!(c.last(), Some(&self.0));
            c.pop();
        });
    }
}

/// A Python value as a value; within a document, a [`Reference`] to one
/// of its objects is that reference.
fn from_python_in(
    obj: &Bound<'_, PyAny>,
    b: &Bindings,
    doc: Option<&Bound<'_, Document>>,
) -> PyResult<Value> {
    // Nesting is as deep as the caller's objects: grow the stack rather
    // than overflow it. The encoder bounds the depth afterwards.
    stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || from_python_at(obj, b, doc))
}

fn from_python_at(
    obj: &Bound<'_, PyAny>,
    b: &Bindings,
    doc: Option<&Bound<'_, Document>>,
) -> PyResult<Value> {
    let py = obj.py();
    // The common case first: a plain `int` (not a bool or an enum member,
    // which are subclasses).
    if obj.is_exact_instance_of::<PyInt>() {
        return int_from_python(obj);
    }
    if obj.is_none() {
        return Ok(Value::None);
    }
    // `bool` is a subclass of `int`: test it first.
    if let Ok(x) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(x.is_true()));
    }
    if obj.is_instance(enum_type(py)?)? {
        let value = from_python_in(&obj.getattr("value")?, b, doc)?;
        // A member of a bound enum stays a typed enum value, so it comes
        // back as the same member.
        if let (Some(ty), Some(raw)) = (
            b.enums.get(&(obj.get_type().as_ptr() as usize)),
            value.as_int(),
        ) {
            let name = obj.getattr("name")?;
            let variant = name
                .cast::<PyString>()
                .ok()
                .map(|n| n.to_str().map(Arc::from))
                .transpose()?;
            return Ok(Value::Enum(Box::new(binal_core::EnumValue {
                value: raw,
                variant,
                ty: Some(ty.clone()),
            })));
        }
        return Ok(value);
    }
    if obj.is_instance_of::<PyInt>() {
        return int_from_python(obj);
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return Ok(Value::Float(f.value()));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::str(s.to_str()?));
    }
    if let Ok(x) = obj.cast::<PyBytes>() {
        return Ok(Value::bytes(x.as_bytes().to_vec()));
    }
    if obj.is_instance_of::<PyByteArray>() || obj.is_instance_of::<PyMemoryView>() {
        let data: Vec<u8> = py.get_type::<PyBytes>().call1((obj,))?.extract()?;
        return Ok(Value::bytes(data));
    }
    // A container that contains itself has no value: only a document's
    // references can describe a cycle.
    let _visit = match obj.is_instance_of::<PyList>()
        || obj.is_instance_of::<PyDict>()
        || b.models.contains_key(&(obj.get_type().as_ptr() as usize))
    {
        true => Some(Visit::enter(obj)?),
        false => None,
    };
    if let Ok(list) = obj.cast::<PyList>() {
        return Ok(Value::Array(
            list.iter()
                .map(|item| from_python_in(&item, b, doc))
                .collect::<PyResult<_>>()?,
        ));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut s = StructValue::new();
        for (k, v) in dict.iter() {
            let key = k
                .cast::<PyString>()
                .map_err(|_| PyTypeError::new_err("struct field names are strings"))?;
            s.insert(key.to_str()?, from_python_in(&v, b, doc)?);
        }
        return Ok(Value::from(s));
    }
    if let Some((name, fields)) = b.models.get(&(obj.get_type().as_ptr() as usize)) {
        let dict = obj.getattr("__dict__")?.cast_into::<PyDict>()?;
        let mut s = StructValue::of_type(name);
        for field in fields {
            if let Some(v) = dict.get_item(field.bind(py))? {
                s.insert(field.bind(py).to_str()?, from_python_in(&v, b, doc)?);
            }
        }
        return Ok(Value::from(s));
    }
    if let Ok(r) = obj.cast::<Reference>() {
        let r = r.get();
        return match doc {
            Some(doc) if r.doc.as_ptr() == doc.as_ptr() => Ok(Value::Ref(ObjectId(r.id))),
            _ => Err(PyTypeError::new_err(
                "a reference can only be used in the document it belongs to",
            )),
        };
    }
    // Anything else -- a tuple, a UUID, a Decimal -- is a host object,
    // for a host conversion to interpret.
    Ok(host(obj))
}

/// The Python object that evaluates a schema's host functions and
/// conversions: `evaluate(function, args, scope)`, `decode(codec,
/// stored, scope)`, `encode(codec, value, scope)`, where `scope` is a
/// dict of the fields read so far and the parameters.
struct PyHost {
    obj: Py<PyAny>,
    bindings: Arc<Bindings>,
    /// The Python exception the host raised, and whether it is a binal
    /// error (re-raised as itself) or another (the cause of the
    /// runtime's error).
    raised: Mutex<Option<(PyErr, bool)>>,
}

impl PyHost {
    /// Call the host; `keep` keeps the result as a Python object.
    fn call(
        &self,
        method: &str,
        keep: bool,
        build: impl for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>>,
    ) -> Result<Value, String> {
        Python::attach(|py| {
            let result = build(py)
                .and_then(|args| self.obj.bind(py).call_method1(method, args))
                .and_then(|r| {
                    if keep {
                        Ok(host(&r))
                    } else {
                        from_python(&r, &self.bindings)
                    }
                });
            result.map_err(|e| {
                let message = e.value(py).to_string();
                // A binal error from the host is re-raised as itself;
                // anything else becomes the runtime's error, with a path.
                let binal = errors_module(py)
                    .and_then(|m| m.getattr("BinalError"))
                    .is_ok_and(|cls| e.is_instance(py, &cls));
                *self.raised.lock().unwrap() = Some((e, binal));
                message
            })
        })
    }

    fn scope<'py>(&self, py: Python<'py>, scope: &HostScope) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, value) in &scope.values {
            dict.set_item(&**name, to_host_python(py, value, &self.bindings)?)?;
        }
        if let Some(it) = &scope.it {
            dict.set_item("it", to_host_python(py, it, &self.bindings)?)?;
        }
        Ok(dict)
    }

    fn take_raised(&self) -> Option<(PyErr, bool)> {
        self.raised.lock().unwrap().take()
    }
}

impl Host for PyHost {
    fn evaluate(
        &self,
        function: u32,
        args: Vec<Value>,
        scope: &HostScope,
    ) -> Result<Value, String> {
        self.call("evaluate", false, |py| {
            let args = PyList::new(
                py,
                args.iter()
                    .map(|a| to_host_python(py, a, &self.bindings))
                    .collect::<PyResult<Vec<_>>>()?,
            )?;
            PyTuple::new(
                py,
                [
                    function.into_pyobject(py)?.into_any(),
                    args.into_any(),
                    self.scope(py, scope)?.into_any(),
                ],
            )
        })
    }

    fn decode(&self, codec: u32, stored: Value, scope: &HostScope) -> Result<Value, String> {
        // A decoded host value stays a Python object.
        self.call("decode", true, |py| {
            PyTuple::new(
                py,
                [
                    codec.into_pyobject(py)?.into_any(),
                    to_host_python(py, &stored, &self.bindings)?,
                    self.scope(py, scope)?.into_any(),
                ],
            )
        })
    }

    fn encode(&self, codec: u32, value: &Value, scope: &HostScope) -> Result<Value, String> {
        self.call("encode", false, |py| {
            PyTuple::new(
                py,
                [
                    codec.into_pyobject(py)?.into_any(),
                    to_host_python(py, value, &self.bindings)?,
                    self.scope(py, scope)?.into_any(),
                ],
            )
        })
    }
}

fn limits_from(limits: Option<&Bound<'_, PyAny>>) -> PyResult<Limits> {
    let Some(obj) = limits else {
        return Ok(Limits::default());
    };
    let get = |name: &str| -> PyResult<u64> { obj.getattr(name)?.extract() };
    Ok(Limits {
        max_field_length: get("max_field_length")?,
        max_collection_size: get("max_collection_size")?,
        max_input_size: get("max_model_size")?,
        max_nesting_depth: get("max_nesting_depth")? as u32,
        max_varint_bytes: get("max_varint_bytes")? as u32,
    })
}

/// The input from `offset` on, as shared bytes: `bytes` is borrowed
/// without copying.
fn input(data: &Bound<'_, PyAny>, offset: usize) -> PyResult<bytes::Bytes> {
    let bytes = if data.is_instance_of::<PyBytes>() {
        let backed: PyBackedBytes = data.extract()?;
        bytes::Bytes::from_owner(backed)
    } else {
        let copied: Vec<u8> = data.py().get_type::<PyBytes>().call1((data,))?.extract()?;
        bytes::Bytes::from(copied)
    };
    if offset > bytes.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "offset {offset} is past the end of the {}-byte input",
            bytes.len()
        )));
    }
    Ok(bytes.slice(offset..))
}

impl Format {
    fn entry<'a>(
        &'a self,
        py: Python<'_>,
        type_name: &str,
        args: &Bound<'_, PyTuple>,
        limits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Entry<'a>> {
        let mut entry = self
            .program
            .entry(type_name)
            .map_err(|e| schema_error(py, &e, None))?;
        if !args.is_empty() {
            let values = args
                .iter()
                .map(|a| from_python(&a, &self.bindings))
                .collect::<PyResult<Vec<_>>>()?;
            entry = entry
                .with_args(values)
                .map_err(|e| schema_error(py, &e, None))?;
        }
        if let Some(h) = &self.host {
            entry = entry.with_host(h.clone());
        }
        Ok(entry.with_limits(limits_from(limits)?))
    }

    /// The error to raise: the host's own binal error if it raised one;
    /// otherwise the runtime's, caused by whatever the host raised.
    fn fail(&self, py: Python<'_>, e: &Error) -> PyErr {
        fail_with(py, self.host.as_ref(), e)
    }

    /// The error for record `record` of a sequence, which starts at
    /// `start`: it says which record failed, and its offset counts from
    /// the start of the input rather than of the record.
    fn record_error(&self, py: Python<'_>, e: &Error, record: usize, start: usize) -> PyErr {
        let err = self.fail(py, e);
        let exc = err.value(py);
        let offset = exc
            .getattr("offset")
            .ok()
            .and_then(|o| o.extract::<usize>().ok());
        // An exception a host function raised may refuse attributes; it
        // is raised as it is.
        let _ = exc.setattr("record", record);
        let _ = exc.setattr("record_start", start);
        if let Some(offset) = offset {
            let _ = exc.setattr("offset", start + offset);
        }
        err
    }
}

#[pymethods]
impl Format {
    /// Compile `.binal` schema text.
    #[new]
    fn new(py: Python<'_>, source: &str) -> PyResult<Self> {
        let program =
            Program::from_source(source).map_err(|e| schema_error(py, &e, Some(source)))?;
        Ok(Format {
            program: Arc::new(program),
            bindings: Arc::default(),
            host: None,
        })
    }

    /// Compile a schema in its JSON form. `classes` maps type names to
    /// the Python classes their values are made of: a struct type to
    /// `(cls, field_names)`, an enum type to its enum class. `host`
    /// evaluates the schema's host functions and conversions.
    #[staticmethod]
    #[pyo3(signature = (json, *, classes = None, host = None))]
    fn from_json(
        py: Python<'_>,
        json: &str,
        classes: Option<&Bound<'_, PyDict>>,
        host: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let program = Program::from_json(json).map_err(|e| schema_error(py, &e, None))?;
        let mut bindings = Bindings::default();
        if let Some(classes) = classes {
            for (name, binding) in classes.iter() {
                let name: String = name.extract()?;
                if let Ok(pair) = binding.cast::<PyTuple>() {
                    let cls = pair.get_item(0)?;
                    let fields: Vec<String> = pair.get_item(1)?.extract()?;
                    bindings.models.insert(
                        cls.as_ptr() as usize,
                        (
                            name.clone(),
                            fields
                                .iter()
                                .map(|f| PyString::new(py, f).unbind())
                                .collect(),
                        ),
                    );
                    bindings.classes.insert(name, cls.unbind());
                } else {
                    bindings
                        .enums
                        .insert(binding.as_ptr() as usize, Arc::from(name.as_str()));
                    bindings.classes.insert(name, binding.unbind());
                }
            }
        }
        let bindings = Arc::new(bindings);
        let host = host.map(|obj| {
            Arc::new(PyHost {
                obj,
                bindings: bindings.clone(),
                raised: Mutex::new(None),
            })
        });
        Ok(Format {
            program: Arc::new(program),
            bindings,
            host,
        })
    }

    /// The names of the format's types, in definition order.
    #[getter]
    fn types(&self) -> Vec<String> {
        self.program.type_names().map(str::to_owned).collect()
    }

    /// The schema in canonical `.binal` text.
    fn to_source(&self) -> String {
        binal_core::print::schema(self.program.schema())
    }

    /// The schema in its JSON form.
    fn to_json(&self) -> String {
        self.program.schema().to_json()
    }

    /// Decode all of `data` from `offset` on as `type_name`.
    #[pyo3(signature = (type_name, data, *args, limits = None, offset = 0))]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
        offset: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data, offset)?;
        let value = py
            .detach(|| entry.decode(data))
            .map_err(|e| self.fail(py, &e))?;
        to_python(py, &value, &self.bindings)
    }

    /// Decode one value from `data` at `offset`; returns the value and
    /// the number of bytes it extends over.
    #[pyo3(signature = (type_name, data, *args, limits = None, offset = 0))]
    fn decode_prefix<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
        offset: usize,
    ) -> PyResult<(Bound<'py, PyAny>, u64)> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data, offset)?;
        let (value, consumed) = py
            .detach(|| entry.decode_prefix(data))
            .map_err(|e| self.fail(py, &e))?;
        Ok((to_python(py, &value, &self.bindings)?, consumed))
    }

    /// Decode records of `type_name` stored back to back, from `offset`
    /// to the end of `data`, in one call. Returns the records, where
    /// each one starts, and where decoding stopped: before the end only
    /// when a record extends over no bytes, which would never progress.
    /// A failure is raised with `record` (the record's index) and
    /// `record_start` set, and its offset counted from the start of
    /// `data`.
    #[pyo3(signature = (type_name, data, *args, limits = None, offset = 0))]
    fn decode_many<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
        offset: usize,
    ) -> PyResult<(Bound<'py, PyList>, Vec<usize>, usize)> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data, offset)?;
        let (values, starts, end, failure) = py.detach(|| {
            let (mut values, mut starts, mut pos) = (Vec::new(), Vec::new(), 0);
            while pos < data.len() {
                match entry.decode_prefix(data.slice(pos..)) {
                    Ok((_, 0)) => break,
                    Ok((value, consumed)) => {
                        values.push(value);
                        starts.push(offset + pos);
                        pos += consumed as usize;
                    }
                    Err(e) => return (values, starts, pos, Some(e)),
                }
            }
            (values, starts, pos, None)
        });
        if let Some(e) = failure {
            return Err(self.record_error(py, &e, values.len(), offset + end));
        }
        let records = values
            .iter()
            .map(|v| to_python(py, v, &self.bindings))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((PyList::new(py, records)?, starts, offset + end))
    }

    /// Encode each of `values` as `type_name`, one after another, in one
    /// call. Returns the bytes and where each record ends. A failure is
    /// raised with `record` and `record_start` set, as `decode_many`
    /// raises it.
    #[pyo3(signature = (type_name, values, *args, limits = None))]
    fn encode_many<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        values: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
        let entry = self.entry(py, type_name, args, limits)?;
        let values = values
            .try_iter()?
            .map(|v| from_python(&v?, &self.bindings))
            .collect::<PyResult<Vec<_>>>()?;
        let result = py.detach(|| {
            let (mut out, mut ends) = (Vec::new(), Vec::new());
            for (i, value) in values.iter().enumerate() {
                match entry.encode(value) {
                    Ok(bytes) => {
                        out.extend_from_slice(&bytes);
                        ends.push(out.len());
                    }
                    Err(e) => return Err((i, out.len(), e)),
                }
            }
            Ok((out, ends))
        });
        match result {
            Ok((out, ends)) => Ok((PyBytes::new(py, &out), ends)),
            Err((i, start, e)) => Err(self.record_error(py, &e, i, start)),
        }
    }

    /// Like `decode_prefix`, also returning where each field of the root
    /// struct was read: a dict of name to `(start_bit, end_bit)`.
    #[pyo3(signature = (type_name, data, *args, limits = None, offset = 0))]
    fn decode_prefix_spans<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
        offset: usize,
    ) -> PyResult<(Bound<'py, PyAny>, u64, Bound<'py, PyDict>)> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data, offset)?;
        let (value, consumed, spans) = py
            .detach(|| entry.decode_prefix_spans(data))
            .map_err(|e| self.fail(py, &e))?;
        let dict = PyDict::new(py);
        for s in spans {
            dict.set_item(s.path, (s.start_bit, s.end_bit))?;
        }
        Ok((to_python(py, &value, &self.bindings)?, consumed, dict))
    }

    /// Where every field of `data` was read: the fields, as (path, type,
    /// space, start_bit, end_bit, value, target), the bytes no field
    /// describes, as (space, start, end), the layout as text, and, if
    /// `data` does not decode, the error and its explanation.
    #[pyo3(signature = (type_name, data, *args, limits = None))]
    fn inspect<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Inspected<'py>> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data, 0)?;
        let (found, layout) = py.detach(|| {
            let found = entry.inspect(data);
            let layout = found.layout();
            (found, layout)
        });
        let fields = found
            .fields
            .iter()
            .map(|f| {
                let value = f
                    .value
                    .as_ref()
                    .map(|v| to_python(py, v, &self.bindings))
                    .transpose()?;
                (
                    &f.path,
                    &f.ty,
                    f.space,
                    f.start_bit,
                    f.end_bit,
                    value,
                    &f.target,
                )
                    .into_pyobject(py)
            })
            .collect::<PyResult<_>>()?;
        Ok((
            fields,
            found.gaps(),
            layout,
            found.error.as_ref().map(|e| self.fail(py, e)),
            found.explain(),
        ))
    }

    /// Encode `value` as `type_name`.
    #[pyo3(signature = (type_name, value, *args, limits = None))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        value: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let entry = self.entry(py, type_name, args, limits)?;
        let value = from_python(value, &self.bindings)?;
        let bytes = py
            .detach(|| entry.encode(&value))
            .map_err(|e| self.fail(py, &e))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Encode `value` and report where each field landed: a list of
    /// `(path, start_bit, end_bit)`.
    #[pyo3(signature = (type_name, value, *args, limits = None))]
    fn encode_with_layout<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        value: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<Span>)> {
        let entry = self.entry(py, type_name, args, limits)?;
        let value = from_python(value, &self.bindings)?;
        let (bytes, spans) = py
            .detach(|| entry.encode_with_layout(&value))
            .map_err(|e| self.fail(py, &e))?;
        Ok((
            PyBytes::new(py, &bytes),
            spans
                .into_iter()
                .map(|s| (s.path, s.start_bit, s.end_bit))
                .collect(),
        ))
    }

    /// Encode `value` over `base`: bytes the schema does not describe
    /// keep their contents.
    #[pyo3(signature = (type_name, base, value, *args, limits = None))]
    fn encode_over<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        base: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let entry = self.entry(py, type_name, args, limits)?;
        let base = input(base, 0)?;
        let value = from_python(value, &self.bindings)?;
        let bytes = py
            .detach(|| entry.encode_over(&base, &value))
            .map_err(|e| self.fail(py, &e))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Decode `data` as `type_name` into a document: its references stay
    /// references, objects are read when first asked for, and encoding
    /// it again is lossless.
    #[pyo3(signature = (type_name, data, *args, limits = None, offset = 0))]
    fn open(
        slf: &Bound<'_, Self>,
        type_name: &str,
        data: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        limits: Option<&Bound<'_, PyAny>>,
        offset: usize,
    ) -> PyResult<Document> {
        let py = slf.py();
        let this = slf.get();
        // Check the type and arguments now, with the binding's errors.
        let entry = this.entry(py, type_name, args, limits)?;
        let owner = DocOwner {
            program: this.program.clone(),
            type_name: type_name.to_owned(),
            args: entry.args().to_vec(),
            limits: entry.limits(),
            host: this.host.clone(),
        };
        drop(entry);
        let data = input(data, offset)?;
        let cell = DocCell::try_new(owner, |owner| owner.entry().open(data))
            .map_err(|e| fail_with(py, this.host.as_ref(), &e))?;
        Ok(Document {
            cell,
            bindings: this.bindings.clone(),
        })
    }

    /// The schema's host functions and conversions, as
    /// `(type, field, kind, number)` with kind `"function"` or
    /// `"conversion"`. Empty for a portable schema.
    fn host_parts(&self) -> Vec<(String, String, &'static str, u32)> {
        self.program
            .schema()
            .host_parts()
            .into_iter()
            .map(|p| {
                let (kind, n) = match p.kind {
                    HostKind::Function(n) => ("function", n),
                    HostKind::Conversion(n) => ("conversion", n),
                };
                (p.type_name, p.field, kind, n)
            })
            .collect()
    }

    /// The encoded size in bytes if every value of `type_name` has the same size.
    fn fixed_size(&self, py: Python<'_>, type_name: &str) -> PyResult<Option<u64>> {
        Ok(self
            .program
            .entry(type_name)
            .map_err(|e| schema_error(py, &e, None))?
            .fixed_size())
    }

    fn __repr__(&self) -> String {
        format!("Format(types={:?})", self.types())
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Format>()?;
    m.add_class::<Document>()?;
    m.add_class::<Reference>()?;
    m.add_class::<UnreadReference>()?;
    Ok(())
}

// -- Documents --------------------------------------------------------

/// What a document needs to read and encode: the program it borrows,
/// and the entry it was opened with.
struct DocOwner {
    program: Arc<Program>,
    type_name: String,
    args: Vec<Value>,
    limits: Limits,
    host: Option<Arc<PyHost>>,
}

impl DocOwner {
    fn entry(&self) -> Entry<'_> {
        let mut entry = self
            .program
            .entry(&self.type_name)
            .expect("checked when the document was opened")
            .with_args(self.args.clone())
            .expect("checked when the document was opened")
            .with_limits(self.limits);
        if let Some(h) = &self.host {
            entry = entry.with_host(h.clone());
        }
        entry
    }
}

type Doc<'a> = binal_core::Document<'a>;

self_cell::self_cell!(
    /// A document together with the program it borrows.
    struct DocCell {
        owner: DocOwner,
        #[not_covariant]
        dependent: Doc,
    }
);

/// A decoded file whose references keep their identity: objects are
/// read when first asked for, shared objects stay shared, and encoding
/// it is lossless.
#[pyclass(unsendable, module = "binal")]
struct Document {
    cell: DocCell,
    bindings: Arc<Bindings>,
}

impl Document {
    fn fail(&self, py: Python<'_>, e: &Error) -> PyErr {
        fail_with(py, self.cell.borrow_owner().host.as_ref(), e)
    }

    fn id_of(slf: &Bound<'_, Self>, reference: &Bound<'_, Reference>) -> PyResult<ObjectId> {
        let r = reference.get();
        if r.doc.as_ptr() != slf.as_ptr() {
            return Err(PyValueError::new_err(
                "the reference belongs to another document",
            ));
        }
        Ok(ObjectId(r.id))
    }
}

#[pymethods]
impl Document {
    /// The root value; references in it are `Reference`s.
    #[getter]
    fn root<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.borrow();
        let doc: Py<Document> = slf.clone().unbind();
        this.cell
            .with_dependent(|_, d| to_python_in(py, d.root(), &this.bindings, Refs::Handles(&doc)))
    }

    /// Replace the root value. A `Reference` keeps pointing to its
    /// object; a plain value where a reference goes is a new object.
    #[setter]
    fn set_root(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let bindings = slf.borrow().bindings.clone();
        let value = from_python_in(value, &bindings, Some(slf))?;
        slf.borrow_mut()
            .cell
            .with_dependent_mut(|_, d| d.set_root(value));
        Ok(())
    }

    /// The value of the object `reference` names, read now if needed.
    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        reference: &Bound<'py, Reference>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let id = Self::id_of(slf, reference)?;
        let doc: Py<Document> = slf.clone().unbind();
        let mut this = slf.borrow_mut();
        let bindings = this.bindings.clone();
        let value = this
            .cell
            .with_dependent_mut(|_, d| d.object(id).map(|o| o.value.clone()));
        let value = value.map_err(|e| this.fail(py, &e))?;
        drop(this);
        to_python_in(py, &value, &bindings, Refs::Handles(&doc))
    }

    /// Replace the value of the object `reference` names: every
    /// reference to it sees the new value.
    fn __setitem__(
        slf: &Bound<'_, Self>,
        reference: &Bound<'_, Reference>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let py = slf.py();
        let id = Self::id_of(slf, reference)?;
        let bindings = slf.borrow().bindings.clone();
        let value = from_python_in(value, &bindings, Some(slf))?;
        let mut this = slf.borrow_mut();
        let result = this.cell.with_dependent_mut(|_, d| d.set_object(id, value));
        result.map_err(|e| this.fail(py, &e))
    }

    /// Whether two references name the same object.
    fn same(
        slf: &Bound<'_, Self>,
        a: &Bound<'_, Reference>,
        b: &Bound<'_, Reference>,
    ) -> PyResult<bool> {
        let py = slf.py();
        let (a, b) = (Self::id_of(slf, a)?, Self::id_of(slf, b)?);
        let mut this = slf.borrow_mut();
        let result = this.cell.with_dependent_mut(|_, d| d.same(a, b));
        result.map_err(|e| this.fail(py, &e))
    }

    /// Where the object `reference` names was read:
    /// `(type_name, space, address, size)`.
    fn location(
        slf: &Bound<'_, Self>,
        reference: &Bound<'_, Reference>,
    ) -> PyResult<(String, usize, u64, u64)> {
        let py = slf.py();
        let id = Self::id_of(slf, reference)?;
        let mut this = slf.borrow_mut();
        let result = this.cell.with_dependent_mut(|_, d| {
            d.object(id)
                .map(|o| (o.type_name.to_string(), o.space, o.address, o.size))
        });
        result.map_err(|e| this.fail(py, &e))
    }

    /// Read every object, including those only other objects refer to.
    fn resolve_all(&mut self, py: Python<'_>) -> PyResult<()> {
        let result = self.cell.with_dependent_mut(|_, d| d.resolve_all());
        result.map_err(|e| self.fail(py, &e))
    }

    /// The objects read so far, each once, as `(reference, value)`.
    fn objects<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<(Reference, Bound<'py, PyAny>)>> {
        let py = slf.py();
        let doc: Py<Document> = slf.clone().unbind();
        let this = slf.borrow();
        this.cell.with_dependent(|_, d| {
            d.objects()
                .map(|(id, o)| {
                    Ok((
                        Reference {
                            doc: doc.clone_ref(py),
                            id: id.0,
                        },
                        to_python_in(py, &o.value, &this.bindings, Refs::Handles(&doc))?,
                    ))
                })
                .collect()
        })
    }

    /// How many bytes of the input the root and the objects read so
    /// far extend over.
    #[getter]
    fn extent(&self) -> u64 {
        self.cell.with_dependent(|_, d| d.extent())
    }

    /// Encode the document, over its input: objects and positioned data
    /// stay where they were read while they fit, and bytes the schema
    /// does not describe are kept.
    fn encode<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let result = self
            .cell
            .with_dependent_mut(|owner, d| owner.entry().encode_document(d));
        let bytes = result.map_err(|e| self.fail(py, &e))?;
        Ok(PyBytes::new(py, &bytes))
    }
}

/// A reference to an object of a document. References are handles:
/// two are equal when they name the same object, however equal the
/// values of different objects are.
#[pyclass(frozen, module = "binal")]
struct Reference {
    doc: Py<Document>,
    id: usize,
}

impl Reference {
    fn identity(&self, py: Python<'_>) -> PyResult<usize> {
        let doc = self.doc.bind(py);
        let mut this = doc.borrow_mut();
        let id = ObjectId(self.id);
        let result = this.cell.with_dependent_mut(|_, d| d.identity(id));
        result.map(|i| i.0).map_err(|e| this.fail(py, &e))
    }
}

#[pymethods]
impl Reference {
    /// The document the referenced object belongs to.
    #[getter]
    fn document(&self, py: Python<'_>) -> Py<Document> {
        self.doc.clone_ref(py)
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.cast::<Reference>() else {
            return Ok(false);
        };
        let other = other.get();
        if other.doc.as_ptr() != self.doc.as_ptr() {
            return Ok(false);
        }
        Ok(self.identity(py)? == other.identity(py)?)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<u64> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.doc.as_ptr() as usize, self.identity(py)?).hash(&mut h);
        Ok(h.finish())
    }

    fn __repr__(&self) -> String {
        format!("Reference(@{})", self.id)
    }
}

/// A reference seen by a Python callable or codec while a document is
/// read or written: the callable cannot follow it, so it is opaque.
#[pyclass(frozen, module = "binal")]
struct UnreadReference {
    id: usize,
}

#[pymethods]
impl UnreadReference {
    fn __repr__(&self) -> String {
        format!("<reference @{}: not readable from a callable>", self.id)
    }
}
