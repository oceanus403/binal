//! Expression evaluation, shared by the decoder and the encoder.
//!
//! The evaluator is pure. What an expression may read -- field values,
//! parameters, layout facts such as `sizeof` -- comes from a [`Facts`]
//! implementation: the decoder answers from what it has read, the
//! encoder from the value it was given and the bytes written so far.
//! When the encoder cannot answer yet (the size of a field not yet
//! written), evaluation stops with [`EvalError::Unresolved`] and the
//! encoder decides what to do: defer, allocate, or report.

use std::io::Read;

use bytes::Bytes;
use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::compile::{CExpr, Tree};
use crate::decode::{STACK_GROWTH, STACK_RED_ZONE};
use crate::error::ErrorKind;
use crate::schema::{BinaryOp, Builtin, UnaryOp};
use crate::value::Value;

pub(crate) enum EvalError {
    /// The value is not known yet (encoding only).
    Unresolved,
    Failed(ErrorKind),
}

impl From<ErrorKind> for EvalError {
    fn from(k: ErrorKind) -> Self {
        EvalError::Failed(k)
    }
}

pub(crate) type EvalResult<T> = Result<T, EvalError>;

fn invalid(message: impl Into<String>) -> EvalError {
    EvalError::Failed(ErrorKind::Invalid(message.into()))
}

/// A language binding's part of a schema: functions it evaluates and
/// conversions between host objects and stored values. A schema that
/// uses them runs only where the binding does.
pub trait Host: Send + Sync {
    /// Evaluate host function `function` with its arguments.
    fn evaluate(&self, function: u32, args: Vec<Value>, scope: &HostScope)
    -> Result<Value, String>;
    /// Convert a stored value to a host value.
    fn decode(&self, codec: u32, stored: Value, scope: &HostScope) -> Result<Value, String>;
    /// Convert a host value to the value to store.
    fn encode(&self, codec: u32, value: &Value, scope: &HostScope) -> Result<Value, String>;
}

/// What a host function sees: the struct's fields read (or given) so far
/// and its parameters, by name, and the element in an `until` condition.
pub struct HostScope {
    pub values: Vec<(std::sync::Arc<str>, Value)>,
    pub it: Option<Value>,
}

/// What an expression can read.
pub(crate) trait Facts {
    fn field(&self, slot: usize) -> EvalResult<&Value>;
    fn param(&self, index: usize) -> &Value;
    fn it(&self) -> Option<&Value>;
    fn index(&self) -> Option<u64>;
    fn start(&self) -> u64;
    fn here(&self) -> u64;
    fn sizeof(&self, slot: usize) -> EvalResult<u64>;
    fn offsetof(&self, slot: usize) -> EvalResult<u64>;
    fn bytesof(&self, slot: usize) -> EvalResult<Bytes>;
    /// The address space being decoded; `None` while encoding.
    fn input(&self) -> Option<&[u8]>;
    fn max_field_length(&self) -> u64;
    /// The host, and the scope a host function sees.
    fn host(&self) -> Option<(&dyn Host, HostScope)> {
        None
    }
}

/// A compiled expression: evaluates against what the decoder or encoder
/// knows.
pub(crate) type Run = Box<dyn Fn(&dyn Facts) -> EvalResult<Value> + Send + Sync>;

/// A compiled place expression -- a field, parameter, `it`, or a member
/// or element of one -- that borrows the value it names rather than
/// copying it: reading `header.page_size` does not copy `header`. It
/// gives `None` when the value has to be computed instead (an element
/// of bytes).
type Place = Box<dyn for<'f> Fn(&'f dyn Facts) -> EvalResult<Option<&'f Value>> + Send + Sync>;

fn place(t: &Tree) -> Option<Place> {
    Some(match t {
        Tree::Field(slot) => {
            let slot = *slot;
            Box::new(move |f| f.field(slot).map(Some))
        }
        Tree::Param(i) => {
            let i = *i;
            Box::new(move |f| Ok(Some(f.param(i))))
        }
        Tree::It => Box::new(|f| {
            f.it()
                .map(Some)
                .ok_or_else(|| invalid("`it` has no value here"))
        }),
        Tree::Member(base, name) => {
            let base = place(base)?;
            let name = name.clone();
            Box::new(move |f| match base(f)? {
                Some(base) => member(base, &name).map(Some),
                None => Ok(None),
            })
        }
        Tree::Index(base, index) => {
            let base = place(base)?;
            let index = compile(index);
            Box::new(move |f| match base(f)? {
                Some(base @ Value::Array(_)) => element(base, to_index(&index(f)?)?).map(Some),
                _ => Ok(None),
            })
        }
        _ => return None,
    })
}

fn member<'v>(base: &'v Value, name: &str) -> EvalResult<&'v Value> {
    match base {
        Value::Struct(s) => s
            .get(name)
            .ok_or_else(|| invalid(format!("the struct has no field `{name}`"))),
        Value::None => Err(invalid(format!("`.{name}` of an absent value"))),
        other => Err(invalid(format!("`.{name}` of {}", other.kind()))),
    }
}

fn element(base: &Value, i: usize) -> EvalResult<&Value> {
    match base {
        Value::Array(items) => items.get(i).ok_or_else(|| {
            invalid(format!(
                "index {i} is out of range for an array of {} elements",
                items.len()
            ))
        }),
        other => Err(invalid(format!("cannot index {}", other.kind()))),
    }
}

pub(crate) fn eval(e: &CExpr, f: &dyn Facts) -> EvalResult<Value> {
    (e.run)(f)
}

/// Compile an expression's tree into one closure per node, so that
/// evaluating it dispatches on nothing: every choice the tree makes
/// statically (the operator, a constant, a slot) is made here, once.
pub(crate) fn compile(t: &Tree) -> Run {
    let Some(place) = place(t) else {
        return computed(t).expect("an expression that is not a place computes its value");
    };
    match computed(t) {
        Some(computed) => Box::new(move |f| match place(f)? {
            Some(v) => Ok(v.clone()),
            None => computed(f),
        }),
        // A field, a parameter, or `it` always names a value.
        None => Box::new(move |f| Ok(place(f)?.cloned().unwrap_or(Value::None))),
    }
}

/// The closure computing a value that is not borrowed from a place:
/// `None` for a field, a parameter, and `it`, which are only places.
fn computed(t: &Tree) -> Option<Run> {
    Some(match t {
        Tree::Field(_) | Tree::Param(_) | Tree::It => return None,
        Tree::Const(v) => {
            let v = v.clone();
            Box::new(move |_| Ok(v.clone()))
        }
        Tree::Member(base, name) => {
            let base = compile(base);
            let name = name.clone();
            Box::new(move |f| Ok(member(&base(f)?, &name)?.clone()))
        }
        Tree::Index(base, index) => {
            let (base, index) = (compile(base), compile(index));
            Box::new(move |f| {
                let base = base(f)?;
                let i = to_index(&index(f)?)?;
                Ok(match &base {
                    Value::Bytes(b) => Value::Int(*b.get(i).ok_or_else(|| {
                        invalid(format!("index {i} is out of range for {} bytes", b.len()))
                    })? as i128),
                    other => element(other, i)?.clone(),
                })
            })
        }
        Tree::Unary(op, inner) => {
            let inner = compile(inner);
            match op {
                UnaryOp::Not => Box::new(move |f| Ok(Value::Bool(!truth(&inner(f)?)?))),
                UnaryOp::Neg => {
                    Box::new(move |f| int_op(&Value::Int(0), &inner(f)?, BinaryOp::Sub))
                }
                UnaryOp::BitNot => Box::new(move |f| {
                    Ok(match inner(f)? {
                        Value::Int(i) => Value::Int(!i),
                        other => Value::from_bigint(!to_big(&other)?),
                    })
                }),
            }
        }
        Tree::Binary(op, a, b) => {
            let (op, a, b) = (*op, compile(a), compile(b));
            match op {
                BinaryOp::And => {
                    Box::new(move |f| Ok(Value::Bool(truth(&a(f)?)? && truth(&b(f)?)?)))
                }
                BinaryOp::Or => {
                    Box::new(move |f| Ok(Value::Bool(truth(&a(f)?)? || truth(&b(f)?)?)))
                }
                _ => Box::new(move |f| binary(op, &a(f)?, &b(f)?)),
            }
        }
        Tree::Cond(c, a, b) => {
            let (c, a, b) = (compile(c), compile(a), compile(b));
            Box::new(move |f| if truth(&c(f)?)? { a(f) } else { b(f) })
        }
        Tree::Sizeof(slot) => {
            let slot = *slot;
            Box::new(move |f| Ok(Value::Int(f.sizeof(slot)? as i128)))
        }
        Tree::Offsetof(slot) => {
            let slot = *slot;
            Box::new(move |f| Ok(Value::Int(f.offsetof(slot)? as i128)))
        }
        Tree::Bytesof(slots) => match slots.as_slice() {
            [slot] => {
                let slot = *slot;
                Box::new(move |f| Ok(Value::bytes(f.bytesof(slot)?)))
            }
            _ => {
                let slots = slots.clone();
                Box::new(move |f| {
                    let mut out = Vec::new();
                    for slot in &slots {
                        out.extend_from_slice(&f.bytesof(*slot)?);
                    }
                    Ok(Value::bytes(out))
                })
            }
        },
        Tree::Call(builtin, args) => {
            let builtin = *builtin;
            let args: Vec<Run> = args.iter().map(compile).collect();
            Box::new(move |f| call(builtin, &args, f))
        }
        Tree::Host(function, args) => {
            let function = *function;
            let args: Vec<Run> = args.iter().map(compile).collect();
            Box::new(move |f| {
                let args = args.iter().map(|a| a(f)).collect::<EvalResult<Vec<_>>>()?;
                let Some((host, mut scope)) = f.host() else {
                    return Err(EvalError::Failed(ErrorKind::Unsupported(
                        "the schema uses host functions, and no host was given".into(),
                    )));
                };
                scope.it = f.it().cloned();
                host.evaluate(function, args, &scope).map_err(invalid)
            })
        }
    })
}

fn call(b: Builtin, args: &[Run], f: &dyn Facts) -> EvalResult<Value> {
    use Builtin::*;
    let arg = |i: usize| args[i](f);
    let bytes_arg = |i: usize| -> EvalResult<Bytes> {
        match arg(i)? {
            Value::Bytes(b) => Ok(b),
            other => Err(invalid(format!(
                "`{}` needs bytes, not {}",
                b.name(),
                other.kind()
            ))),
        }
    };
    Ok(match b {
        Start => Value::Int(f.start() as i128),
        Here => Value::Int(f.here() as i128),
        Index => Value::Int(
            f.index()
                .ok_or_else(|| invalid("`index()` outside an array element"))? as i128,
        ),
        InputSize => match f.input() {
            Some(input) => Value::Int(input.len() as i128),
            None => return Err(EvalError::Unresolved),
        },
        Rfind => {
            let needle = bytes_arg(0)?;
            let Some(input) = f.input() else {
                return Err(EvalError::Unresolved);
            };
            if needle.is_empty() || needle.len() > input.len() {
                return Err(invalid("`rfind` found no match"));
            }
            match input.windows(needle.len()).rposition(|w| w == &needle[..]) {
                Some(pos) => Value::Int(pos as i128),
                None => {
                    return Err(invalid(format!(
                        "`rfind` found no {}",
                        Value::bytes(needle)
                    )));
                }
            }
        }
        Zeros => {
            let n = to_index(&arg(0)?)?;
            if n as u64 > f.max_field_length() {
                return Err(EvalError::Failed(ErrorKind::Limit {
                    limit: "max_field_length",
                    max: f.max_field_length(),
                    actual: n as u64,
                }));
            }
            Value::bytes(vec![0u8; n])
        }
        Inflate => {
            let data = bytes_arg(0)?;
            let limit = f.max_field_length();
            let mut out = Vec::new();
            let mut decoder = flate2::read::DeflateDecoder::new(&data[..]).take(limit + 1);
            decoder
                .read_to_end(&mut out)
                .map_err(|e| invalid(format!("`inflate` failed: {e}")))?;
            if out.len() as u64 > limit {
                return Err(EvalError::Failed(ErrorKind::Limit {
                    limit: "max_field_length",
                    max: limit,
                    actual: out.len() as u64,
                }));
            }
            Value::bytes(out)
        }
        Octal => Value::Int(octal(&bytes_arg(0)?).ok_or_else(|| {
            invalid("`octal` takes up to 42 ASCII octal digits, space-padded or NUL-ended")
        })?),
        Crc8 | Crc16 | Crc16Modbus | Crc32 | Crc32c | Crc64 | Adler32 => {
            Value::Int(checksum(b, &bytes_arg(0)?))
        }
        Len => match arg(0)? {
            Value::Array(a) => Value::Int(a.len() as i128),
            Value::Bytes(b) => Value::Int(b.len() as i128),
            other => return Err(invalid(format!("`len` of {}", other.kind()))),
        },
        Min | Max => {
            let (x, y) = (arg(0)?, arg(1)?);
            let less = compare(&x, &y)? == std::cmp::Ordering::Less;
            if less == (b == Min) { x } else { y }
        }
        Sizeof | Offsetof | Bytesof => unreachable!("lowered to dedicated nodes"),
    })
}

fn octal(text: &[u8]) -> Option<i128> {
    let text = text.strip_suffix(b"\0").unwrap_or(text);
    let text = text.strip_suffix(b" ").unwrap_or(text);
    let digits = text.trim_ascii_start();
    if digits.is_empty() || digits.len() > 42 {
        return None;
    }
    digits.iter().try_fold(0i128, |n, &d| {
        (b'0'..=b'7')
            .contains(&d)
            .then(|| n << 3 | i128::from(d - b'0'))
    })
}

pub(crate) fn checksum(b: Builtin, data: &[u8]) -> i128 {
    use crc::*;
    match b {
        Builtin::Crc8 => Crc::<u8>::new(&CRC_8_SMBUS).checksum(data) as i128,
        Builtin::Crc16 => Crc::<u16>::new(&CRC_16_IBM_3740).checksum(data) as i128,
        Builtin::Crc16Modbus => Crc::<u16>::new(&CRC_16_MODBUS).checksum(data) as i128,
        Builtin::Crc32 => Crc::<u32>::new(&CRC_32_ISO_HDLC).checksum(data) as i128,
        Builtin::Crc32c => Crc::<u32>::new(&CRC_32_ISCSI).checksum(data) as i128,
        Builtin::Crc64 => Crc::<u64>::new(&CRC_64_XZ).checksum(data) as i128,
        Builtin::Adler32 => adler2::adler32_slice(data) as i128,
        _ => unreachable!(),
    }
}

pub(crate) fn truth(v: &Value) -> EvalResult<bool> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(invalid(format!(
            "a condition is {}, not a boolean",
            other.kind()
        ))),
    }
}

/// A non-negative integer usable as a size, count, or position.
pub(crate) fn to_u64(v: &Value, what: &str) -> EvalResult<u64> {
    match v.as_int() {
        Some(i) if i >= 0 => {
            u64::try_from(i).map_err(|_| invalid(format!("{what} {i} is too large")))
        }
        Some(i) => Err(invalid(format!("{what} is negative ({i})"))),
        None => match v {
            Value::BigInt(b) => Err(invalid(format!("{what} {b} is too large"))),
            other => Err(invalid(format!(
                "{what} is {}, not an integer",
                other.kind()
            ))),
        },
    }
}

fn to_index(v: &Value) -> EvalResult<usize> {
    to_u64(v, "the index").map(|i| i as usize)
}

fn to_big(v: &Value) -> EvalResult<BigInt> {
    match v {
        Value::Int(i) => Ok(BigInt::from(*i)),
        Value::BigInt(b) => Ok((**b).clone()),
        Value::Enum(e) => Ok(BigInt::from(e.value)),
        other => Err(invalid(format!("arithmetic on {}", other.kind()))),
    }
}

fn int_op(a: &Value, b: &Value, op: BinaryOp) -> EvalResult<Value> {
    use BinaryOp::*;
    if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
        let small = match op {
            Add => x.checked_add(y),
            Sub => x.checked_sub(y),
            Mul => x.checked_mul(y),
            Div | Rem if y == 0 => return Err(invalid("division by zero")),
            Div => floor_div(x, y),
            Rem => floor_div(x, y).map(|q| x - q * y),
            BitAnd => Some(x & y),
            BitOr => Some(x | y),
            BitXor => Some(x ^ y),
            Shl | Shr if !(0..=4096).contains(&y) => {
                return Err(invalid(format!("shift by {y} is out of range")));
            }
            Shl => (y < 127).then(|| x.checked_mul(1i128 << y)).flatten(),
            Shr => Some(if y >= 127 {
                if x < 0 { -1 } else { 0 }
            } else {
                x >> y
            }),
            _ => unreachable!(),
        };
        if let Some(v) = small {
            return Ok(Value::Int(v));
        }
    }
    let (x, y) = (to_big(a)?, to_big(b)?);
    Ok(Value::from_bigint(match op {
        Add => x + y,
        Sub => x - y,
        Mul => x * y,
        Div | Rem if y.is_zero() => return Err(invalid("division by zero")),
        Div => big_floor_div(&x, &y),
        Rem => {
            let q = big_floor_div(&x, &y);
            x - q * y
        }
        BitAnd => x & y,
        BitOr => x | y,
        BitXor => x ^ y,
        Shl => {
            x << y
                .to_usize()
                .ok_or_else(|| invalid("shift is out of range"))?
        }
        Shr => {
            x >> y
                .to_usize()
                .ok_or_else(|| invalid("shift is out of range"))?
        }
        _ => unreachable!(),
    }))
}

/// Integer division rounds toward negative infinity, and the remainder
/// takes the divisor's sign, in every language binal targets.
fn floor_div(x: i128, y: i128) -> Option<i128> {
    let q = x.checked_div(y)?;
    Some(if x % y != 0 && ((x < 0) != (y < 0)) {
        q - 1
    } else {
        q
    })
}

fn big_floor_div(x: &BigInt, y: &BigInt) -> BigInt {
    let q = x / y;
    if !(x % y).is_zero() && (x.is_negative() != y.is_negative()) {
        q - 1
    } else {
        q
    }
}

fn binary(op: BinaryOp, a: &Value, b: &Value) -> EvalResult<Value> {
    use BinaryOp::*;
    Ok(match op {
        Eq => Value::Bool(values_equal(a, b)),
        Ne => Value::Bool(!values_equal(a, b)),
        Lt => Value::Bool(compare(a, b)?.is_lt()),
        Le => Value::Bool(compare(a, b)?.is_le()),
        Gt => Value::Bool(compare(a, b)?.is_gt()),
        Ge => Value::Bool(compare(a, b)?.is_ge()),
        _ => int_op(a, b, op)?,
    })
}

fn compare(a: &Value, b: &Value) -> EvalResult<std::cmp::Ordering> {
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => x
            .partial_cmp(y)
            .ok_or_else(|| invalid("comparison with NaN")),
        _ => match (a.as_int(), b.as_int()) {
            (Some(x), Some(y)) => Ok(x.cmp(&y)),
            _ => Ok(to_big(a)?.cmp(&to_big(b)?)),
        },
    }
}

/// Equality as expressions see it: an enum value equals its raw
/// integer, and integers compare by value.
pub(crate) fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| values_equal(p, q))
        }
        (Value::Struct(x), Value::Struct(y)) => {
            x.len() == y.len()
                && stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
                    x.iter()
                        .zip(y.iter())
                        .all(|((n1, v1), (n2, v2))| n1 == n2 && values_equal(v1, v2))
                })
        }
        _ => match (a.as_int(), b.as_int()) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        },
    }
}
