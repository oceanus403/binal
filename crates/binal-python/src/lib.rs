//! `binal._native`: the binal runtime for Python.
//!
//! One class, `Format`, compiles a schema and runs it. Values cross the
//! boundary in their natural Python form:
//!
//! | schema value | Python                                       |
//! |--------------|----------------------------------------------|
//! | integer      | `int` (any size)                             |
//! | float        | `float`                                      |
//! | bool / flag  | `bool`                                       |
//! | bytes        | `bytes` (any buffer is accepted to encode)   |
//! | str          | `str`                                        |
//! | array        | `list` (any sequence is accepted to encode)  |
//! | struct       | `dict`, fields in declaration order          |
//! | enum value   | variant name `str`, or `int` if unnamed      |
//! | absent       | `None`                                       |

use std::sync::Arc;

use binal_core::{Entry, Error, ErrorKind, Limits, Phase, Program, SchemaError, StructValue, Value};
use num_bigint::BigInt;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyMemoryView, PyString, PyTuple};

/// A compiled binary format.
#[pyclass(frozen, module = "binal")]
struct Format {
    program: Arc<Program>,
}

fn errors_module(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    MODULE.get_or_try_init(py, || Ok(py.import("binal.errors")?.unbind())).map(|m| m.bind(py))
}

fn schema_error(py: Python<'_>, e: &SchemaError, source: Option<&str>) -> PyErr {
    let message = match source {
        Some(src) => e.render(src),
        None => e.message.clone(),
    };
    match errors_module(py).and_then(|m| m.getattr("SchemaError")).and_then(|cls| cls.call1((message,))) {
        Ok(exc) => PyErr::from_value(exc),
        Err(err) => err,
    }
}

fn data_error(py: Python<'_>, e: &Error) -> PyErr {
    let result = (|| -> PyResult<Bound<'_, PyAny>> {
        let module = errors_module(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("path", &e.path)?;
        kwargs.set_item("offset", e.offset)?;
        let class = match e.phase {
            Phase::Decode => {
                kwargs.set_item("reason", e.reason())?;
                kwargs.set_item("is_incomplete", e.is_incomplete())?;
                if let ErrorKind::UnexpectedEnd { needed, available } = e.kind {
                    kwargs.set_item("claimed", needed)?;
                    kwargs.set_item("available", available)?;
                }
                "DecodeError"
            }
            Phase::Encode => "EncodeError",
        };
        module.getattr(class)?.call((e.reason(),), Some(&kwargs))
    })();
    match result {
        Ok(exc) => PyErr::from_value(exc),
        Err(err) => err,
    }
}

fn to_python<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        // Beyond 128 bits: through decimal text, which `int` parses exactly.
        Value::BigInt(b) => py.get_type::<PyInt>().call1((b.to_string(),))?,
        Value::Float(f) => PyFloat::new(py, *f).into_any(),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Bytes(b) => PyBytes::new(py, b).into_any(),
        Value::Str(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(to_python(py, item)?)?;
            }
            list.into_any()
        }
        Value::Struct(s) => {
            let dict = PyDict::new(py);
            for (name, value) in s.iter() {
                dict.set_item(name, to_python(py, value)?)?;
            }
            dict.into_any()
        }
        Value::Enum(e) => match &e.variant {
            Some(name) => PyString::new(py, name).into_any(),
            None => e.value.into_pyobject(py)?.into_any(),
        },
        // `decode` replaces references by their objects; documents,
        // which keep them, are not exposed to Python yet.
        Value::Ref(id) => return Err(PyTypeError::new_err(format!("unexpected reference @{}", id.0))),
        Value::None => py.None().into_bound(py),
    })
}

fn from_python(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::None);
    }
    // `bool` is a subclass of `int`: test it first.
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(match obj.extract::<i128>() {
            Ok(i) => Value::Int(i),
            Err(_) => {
                let text = obj.str()?;
                Value::from_bigint(text.to_str()?.parse::<BigInt>().map_err(|e| PyTypeError::new_err(e.to_string()))?)
            }
        });
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return Ok(Value::Float(f.value()));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::Str(s.to_str()?.to_owned()));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(Value::bytes(b.as_bytes().to_vec()));
    }
    if obj.is_instance_of::<PyByteArray>() || obj.is_instance_of::<PyMemoryView>() {
        let data: Vec<u8> = obj.py().get_type::<PyBytes>().call1((obj,))?.extract()?;
        return Ok(Value::bytes(data));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut s = StructValue::new();
        for (k, v) in dict.iter() {
            let key = k.cast::<PyString>().map_err(|_| PyTypeError::new_err("struct field names are strings"))?;
            s.insert(key.to_str()?, from_python(&v)?);
        }
        return Ok(Value::Struct(s));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return Ok(Value::Array(obj.try_iter()?.map(|item| from_python(&item?)).collect::<PyResult<_>>()?));
    }
    Err(PyTypeError::new_err(format!(
        "cannot encode a value of type {}; use int, float, bool, bytes, str, list, dict, or None",
        obj.get_type().name()?
    )))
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

impl Format {
    fn entry<'a>(&'a self, py: Python<'_>, type_name: &str, args: &Bound<'_, PyTuple>, limits: Option<&Bound<'_, PyAny>>) -> PyResult<Entry<'a>> {
        let mut entry = self.program.entry(type_name).map_err(|e| schema_error(py, &e, None))?;
        if !args.is_empty() {
            let values = args.iter().map(|a| from_python(&a)).collect::<PyResult<Vec<_>>>()?;
            entry = entry.with_args(values).map_err(|e| schema_error(py, &e, None))?;
        }
        Ok(entry.with_limits(limits_from(limits)?))
    }
}

/// The input as shared bytes: `bytes` is borrowed without copying.
fn input(data: &Bound<'_, PyAny>) -> PyResult<bytes::Bytes> {
    if data.is_instance_of::<PyBytes>() {
        let backed: PyBackedBytes = data.extract()?;
        return Ok(bytes::Bytes::from_owner(backed));
    }
    let copied: Vec<u8> = data.py().get_type::<PyBytes>().call1((data,))?.extract()?;
    Ok(bytes::Bytes::from(copied))
}

#[pymethods]
impl Format {
    /// Compile `.binal` schema text.
    #[new]
    fn new(py: Python<'_>, source: &str) -> PyResult<Self> {
        let program = Program::from_source(source).map_err(|e| schema_error(py, &e, Some(source)))?;
        Ok(Format { program: Arc::new(program) })
    }

    /// Compile a schema in its JSON form.
    #[staticmethod]
    fn from_json(py: Python<'_>, json: &str) -> PyResult<Self> {
        let program = Program::from_json(json).map_err(|e| schema_error(py, &e, None))?;
        Ok(Format { program: Arc::new(program) })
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

    /// Decode all of `data` as `type_name`.
    #[pyo3(signature = (type_name, data, *args, limits = None))]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data)?;
        let value = py.detach(|| entry.decode(data)).map_err(|e| data_error(py, &e))?;
        to_python(py, &value)
    }

    /// Decode one value from the start of `data`; returns the value and
    /// the number of bytes it extends over.
    #[pyo3(signature = (type_name, data, *args, limits = None))]
    fn decode_prefix<'py>(
        &self,
        py: Python<'py>,
        type_name: &str,
        data: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        limits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyAny>, u64)> {
        let entry = self.entry(py, type_name, args, limits)?;
        let data = input(data)?;
        let (value, consumed) = py.detach(|| entry.decode_prefix(data)).map_err(|e| data_error(py, &e))?;
        Ok((to_python(py, &value)?, consumed))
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
        let value = from_python(value)?;
        let bytes = py.detach(|| entry.encode(&value)).map_err(|e| data_error(py, &e))?;
        Ok(PyBytes::new(py, &bytes))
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
        let base = input(base)?;
        let value = from_python(value)?;
        let bytes = py.detach(|| entry.encode_over(&base, &value)).map_err(|e| data_error(py, &e))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// The encoded size in bytes if every value of `type_name` has the same size.
    fn fixed_size(&self, py: Python<'_>, type_name: &str) -> PyResult<Option<u64>> {
        Ok(self.program.entry(type_name).map_err(|e| schema_error(py, &e, None))?.fixed_size())
    }

    fn __repr__(&self) -> String {
        format!("Format(types={:?})", self.types())
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Format>()?;
    Ok(())
}
