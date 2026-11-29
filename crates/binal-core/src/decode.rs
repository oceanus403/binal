//! Decoding: bytes to [`Value`]s, by walking the compiled program.
//!
//! The input is one address space. Each struct reads its fields in
//! order from a cursor; a positioned field (`at`) reads from a copy of
//! the cursor moved to its position, leaving the sequential cursor
//! where it was. A frame bounds its value to a region of the input,
//! and the value must cover the whole region. Decoded `bytes` share
//! the input buffer.

use bytes::Bytes;

use crate::compile::{Body, CCount, CExpr, CFrame, FieldPlan, MemberPlan, Node, Program, StructPlan, TypeId};
use crate::error::{Error, ErrorKind, Limits, Phase};
use crate::eval::{EvalError, EvalResult, Facts, eval, to_u64, truth, values_equal};
use crate::io::Reader;
use crate::scalar;
use crate::schema::{ByteOrder, VarIntKind};
use crate::value::{StructValue, Value};

pub(crate) const STACK_RED_ZONE: usize = 128 * 1024;
pub(crate) const STACK_GROWTH: usize = 4 * 1024 * 1024;

pub(crate) struct Decoder<'p> {
    prog: &'p Program,
    input: Bytes,
    limits: Limits,
    depth: u32,
    /// The furthest byte any read reached.
    pub extent: u64,
    /// Positioned reads in progress, to reject cyclic references.
    in_flight: Vec<(usize, u64)>,
}

fn err(kind: ErrorKind) -> Error {
    Error::new(Phase::Decode, kind)
}

fn invalid(message: impl Into<String>) -> Error {
    err(ErrorKind::Invalid(message.into()))
}

fn from_eval(e: EvalError) -> Error {
    match e {
        EvalError::Failed(kind) => err(kind),
        EvalError::Unresolved => invalid("an expression could not be evaluated"),
    }
}

/// The values and layout of the struct being decoded.
pub(crate) struct Frame {
    values: Vec<Value>,
    /// Bit range of each field that has been read.
    spans: Vec<Option<(u64, u64)>>,
    params: Vec<Value>,
    start: u64,
}

impl Frame {
    fn new(n: usize, params: Vec<Value>, start: u64) -> Self {
        Frame {
            values: vec![Value::None; n],
            spans: vec![None; n],
            params,
            start,
        }
    }
}

/// What an expression sees while decoding.
struct Scope<'a> {
    frame: &'a Frame,
    input: &'a [u8],
    it: Option<&'a Value>,
    index: Option<u64>,
    limits: &'a Limits,
}

impl Facts for Scope<'_> {
    fn field(&self, slot: usize) -> EvalResult<Value> {
        Ok(self.frame.values[slot].clone())
    }
    fn param(&self, index: usize) -> Value {
        self.frame.params[index].clone()
    }
    fn it(&self) -> Option<&Value> {
        self.it
    }
    fn index(&self) -> Option<u64> {
        self.index
    }
    fn start(&self) -> u64 {
        self.frame.start
    }
    fn sizeof(&self, slot: usize) -> EvalResult<u64> {
        let (s, e) = self.span(slot)?;
        Ok(e.div_ceil(8) - s / 8)
    }
    fn offsetof(&self, slot: usize) -> EvalResult<u64> {
        Ok(self.span(slot)?.0 / 8)
    }
    fn bytesof(&self, slot: usize) -> EvalResult<Bytes> {
        let (s, e) = self.span(slot)?;
        Ok(Bytes::copy_from_slice(&self.input[(s / 8) as usize..e.div_ceil(8) as usize]))
    }
    fn input(&self) -> Option<&[u8]> {
        Some(self.input)
    }
    fn max_field_length(&self) -> u64 {
        self.limits.max_field_length
    }
}

impl Scope<'_> {
    fn span(&self, slot: usize) -> EvalResult<(u64, u64)> {
        self.frame.spans[slot].ok_or(EvalError::Failed(ErrorKind::Invalid("the field is absent, so it has no size or position".into())))
    }
}

/// The byte order in effect, and what to do when none is.
#[derive(Clone, Copy)]
struct Order(Option<ByteOrder>);

impl Order {
    fn get(self, explicit: Option<ByteOrder>) -> Result<ByteOrder, Error> {
        explicit.or(self.0).ok_or_else(|| {
            err(ErrorKind::Unsupported(
                "no byte order is in effect for this multi-byte value; add `byte_order little` or `byte_order big` to the struct".into(),
            ))
        })
    }
}

impl<'p> Decoder<'p> {
    pub fn new(prog: &'p Program, input: Bytes, limits: Limits) -> Self {
        Decoder {
            prog,
            input,
            limits,
            depth: 0,
            extent: 0,
            in_flight: Vec::new(),
        }
    }

    pub fn decode_root(&mut self, id: TypeId, args: Vec<Value>, reader: &mut Reader) -> Result<Value, Error> {
        if self.input.len() as u64 > self.limits.max_input_size {
            return Err(err(ErrorKind::Limit {
                limit: "max_input_size",
                max: self.limits.max_input_size,
                actual: self.input.len() as u64,
            }));
        }
        let value = self.decode_type(id, args, reader, Order(None))?;
        self.extent = self.extent.max(reader.byte_pos());
        Ok(value)
    }

    fn scope<'a>(&'a self, frame: &'a Frame, index: Option<u64>) -> Scope<'a> {
        Scope {
            frame,
            input: &self.input,
            it: None,
            index,
            limits: &self.limits,
        }
    }

    fn eval(&self, e: &CExpr, frame: &Frame, index: Option<u64>) -> Result<Value, Error> {
        eval(e, &self.scope(frame, index)).map_err(from_eval)
    }

    fn eval_u64(&self, e: &CExpr, frame: &Frame, index: Option<u64>, what: &str) -> Result<u64, Error> {
        let v = self.eval(e, frame, index)?;
        to_u64(&v, what).map_err(from_eval)
    }

    fn decode_type(&mut self, id: TypeId, args: Vec<Value>, r: &mut Reader, order: Order) -> Result<Value, Error> {
        if self.depth >= self.limits.max_nesting_depth {
            return Err(err(ErrorKind::Limit {
                limit: "max_nesting_depth",
                max: self.limits.max_nesting_depth as u64,
                actual: self.depth as u64 + 1,
            })
            .at(r.byte_pos()));
        }
        self.depth += 1;
        let prog = self.prog;
        // Nesting is bounded by `max_nesting_depth`, not by the native
        // stack: grow it when a deeply nested input needs more.
        let result = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || match &prog.types[id].body {
            Body::Struct(plan) => self.decode_struct(plan, args, r, order),
            Body::Alias(node) => {
                let frame = Frame::new(0, args, r.byte_pos());
                self.decode_node(node, r, &frame, None, order)
            }
            Body::Enum(_) => unreachable!("enums are decoded as Node::Enum"),
        });
        self.depth -= 1;
        result
    }

    fn decode_struct(&mut self, plan: &StructPlan, params: Vec<Value>, r: &mut Reader, inherited: Order) -> Result<Value, Error> {
        let entry_bit_order = r.bit_order;
        let mut frame = Frame::new(plan.fields.len(), params, r.byte_pos());
        let mut order = inherited;
        for member in &plan.members {
            match member {
                MemberPlan::ByteOrder(e) => {
                    order = Order(Some(byte_order_value(&self.eval(e, &frame, None)?)?));
                }
                MemberPlan::BitOrder(o) => r.set_bit_order(*o),
                MemberPlan::Let(slot, e) => {
                    let v = self.eval(e, &frame, None).map_err(|e| e.within(&plan.fields[*slot].name))?;
                    frame.values[*slot] = v;
                }
                MemberPlan::Field(slot) => {
                    let field = &plan.fields[*slot];
                    self.decode_field(field, *slot, &mut frame, r, order).map_err(|e| e.within(&field.name))?;
                }
            }
        }
        r.set_bit_order(entry_bit_order);
        if plan.has_deferred {
            for (slot, field) in plan.fields.iter().enumerate() {
                self.verify_field(field, slot, &frame).map_err(|e| e.within(&field.name))?;
            }
        }
        let mut out = StructValue::with_capacity(plan.fields.len());
        for (field, value) in plan.fields.iter().zip(frame.values) {
            if !field.anonymous {
                out.push(field.name.clone(), value);
            }
        }
        Ok(Value::Struct(out))
    }

    fn decode_field(&mut self, field: &FieldPlan, slot: usize, frame: &mut Frame, r: &mut Reader, order: Order) -> Result<(), Error> {
        if let Some(cond) = &field.condition {
            let present = truth(&self.eval(cond, frame, None)?).map_err(from_eval)?;
            if !present {
                return Ok(());
            }
        }
        let mut cursor = match &field.position {
            Some(pos) => {
                let at = self.eval_u64(pos, frame, None, "the position")?;
                if at > self.input.len() as u64 {
                    return Err(invalid(format!("position {at} is past the end of the {}-byte input", self.input.len())));
                }
                let key = (field as *const FieldPlan as usize, at);
                if self.in_flight.contains(&key) {
                    return Err(invalid(format!("cyclic reference: this field is already being read at position {at}")).at(at));
                }
                self.in_flight.push(key);
                Some(Reader::at(at, self.input.len() as u64, r.bit_order))
            }
            None => None,
        };
        let result = (|| {
            let reader = cursor.as_mut().unwrap_or(r);
            if let Some(align) = &field.align {
                let n = self.eval_u64(align, frame, None, "the alignment")?;
                if n == 0 {
                    return Err(invalid("the alignment is zero"));
                }
                reader.align();
                let pad = (n - reader.byte_pos() % n) % n;
                let range = reader.take(pad)?;
                if self.input[range.clone()].iter().any(|&b| b != 0) {
                    return Err(invalid("alignment padding is not zero").at(range.start as u64));
                }
            }
            let outer_first = reader.first.take();
            let value = self.decode_node(&field.node, reader, frame, None, order);
            let start = reader.first.unwrap_or(reader.pos);
            reader.first = outer_first.or(reader.first);
            Ok((value?, start, reader.pos))
        })();
        if let Some(c) = &cursor {
            self.in_flight.pop();
            self.extent = self.extent.max(c.byte_pos());
        }
        let (value, start, end) = result?;
        frame.values[slot] = value;
        frame.spans[slot] = Some((start, end));
        Ok(())
    }

    fn verify_field(&self, field: &FieldPlan, slot: usize, frame: &Frame) -> Result<(), Error> {
        if frame.spans[slot].is_none() {
            return Ok(());
        }
        let offset = frame.spans[slot].map(|(s, _)| s / 8).unwrap_or(0);
        if let Some(expr) = &field.value {
            let expected = self.eval(expr, frame, None)?;
            let actual = &frame.values[slot];
            if !values_equal(&expected, actual) {
                return Err(err(ErrorKind::Mismatch {
                    expected: expected.to_string(),
                    actual: actual.to_string(),
                })
                .at(offset));
            }
        }
        for (check, text) in &field.checks {
            if !truth(&self.eval(check, frame, None)?).map_err(from_eval)? {
                return Err(err(ErrorKind::CheckFailed(text.clone())).at(offset));
            }
        }
        Ok(())
    }

    fn decode_node(&mut self, node: &Node, r: &mut Reader, frame: &Frame, index: Option<u64>, order: Order) -> Result<Value, Error> {
        let at = r.byte_pos();
        Ok(match node {
            Node::Int(t) => {
                if t.bits % 8 == 0 {
                    let o = if t.bits == 8 { ByteOrder::Big } else { order.get(t.byte_order)? };
                    let range = r.take(t.bits as u64 / 8)?;
                    scalar::int_from_bytes(&self.input[range], o, t.signed)
                } else {
                    let raw = r.read_bits(&self.input, t.bits)?;
                    scalar::int_from_raw(raw, t.bits, t.signed)
                }
            }
            Node::Bits { width, signed } => {
                let w = self.eval_u64(width, frame, index, "the bit width")?;
                if !(1..=128).contains(&w) {
                    return Err(invalid(format!("the bit width {w} is not between 1 and 128")));
                }
                let raw = r.read_bits(&self.input, w as u32)?;
                scalar::int_from_raw(raw, w as u32, *signed)
            }
            Node::Float { format, byte_order } => {
                let o = order.get(*byte_order)?;
                let range = r.take(format.bits() as u64 / 8)?;
                Value::Float(scalar::float_from_bytes(&self.input[range], *format, o))
            }
            Node::Bool => {
                let range = r.take(1)?;
                match self.input[range.start] {
                    0 => Value::Bool(false),
                    1 => Value::Bool(true),
                    b => return Err(invalid(format!("a bool byte is 0 or 1, not {b}")).at(at)),
                }
            }
            Node::Flag => Value::Bool(r.read_bits(&self.input, 1)? == 1),
            Node::VarInt(kind) => {
                r.align();
                let start = (r.pos / 8) as usize;
                let window = &self.input[start..r.end as usize];
                match scalar::varint_decode(window, *kind, self.limits.max_varint_bytes).map_err(|m| invalid(m).at(at))? {
                    Some((v, len)) => {
                        r.take(len as u64)?;
                        v
                    }
                    None => {
                        let needed = if *kind == VarIntKind::Sqlite { 9 } else { window.len() as u64 + 1 };
                        return Err(if r.framed {
                            invalid("a varint runs past the end of its region").at(at)
                        } else {
                            r.short(needed)
                        });
                    }
                }
            }
            Node::Bytes => Value::Bytes(self.rest(r)?),
            Node::Str(enc) => {
                let raw = self.rest(r)?;
                Value::Str(scalar::decode_text(&raw, *enc).map_err(|m| invalid(m).at(at))?)
            }
            Node::Array { element, count } => self.decode_array(element, count, r, frame, order)?,
            Node::Type { id, args } => {
                let args = args.iter().map(|a| self.eval(a, frame, index)).collect::<Result<Vec<_>, _>>()?;
                self.decode_type(*id, args, r, order)?
            }
            Node::Enum { id } => {
                let Body::Enum(plan) = &self.prog.types[*id].body else { unreachable!() };
                let raw = self.decode_node(&Node::Int(plan.repr), r, frame, index, order)?;
                let raw = raw.as_int().expect("enum representations fit i128");
                match plan.value(raw) {
                    Some(e) => Value::Enum(e),
                    None => {
                        return Err(invalid(format!("{raw} is not a value of enum `{}`", self.prog.types[*id].name)).at(at));
                    }
                }
            }
            Node::Match { selector, arms } => {
                let key = self.eval(selector, frame, index)?;
                let arm = arms.iter().find(|(p, _)| p.as_ref().is_none_or(|p| values_equal(p, &key)));
                match arm {
                    Some((_, node)) => self.decode_node(node, r, frame, index, order)?,
                    None => return Err(invalid(format!("no match arm for {key}")).at(at)),
                }
            }
            Node::Framed { inner, frame: f } => self.decode_framed(inner, f, r, frame, index, order)?,
        })
    }

    /// The rest of the region, as bytes sharing the input.
    fn rest(&self, r: &mut Reader) -> Result<Bytes, Error> {
        let n = r.remaining();
        if n > self.limits.max_field_length {
            return Err(err(ErrorKind::Limit {
                limit: "max_field_length",
                max: self.limits.max_field_length,
                actual: n,
            })
            .at(r.byte_pos()));
        }
        let range = r.take(n)?;
        Ok(self.input.slice(range))
    }

    fn decode_framed(&mut self, inner: &Node, f: &CFrame, r: &mut Reader, frame: &Frame, index: Option<u64>, order: Order) -> Result<Value, Error> {
        let (size, skip) = match f {
            CFrame::Size(e) => (self.eval_u64(e, frame, index, "the size")?, 0),
            CFrame::Padded { size, .. } => (self.eval_u64(size, frame, index, "the size")?, 0),
            CFrame::Prefix(prefix) => {
                let len = self.decode_node(prefix, r, frame, index, order)?;
                (to_u64(&len, "the length prefix").map_err(from_eval)?, 0)
            }
            CFrame::Terminated { terminator, unit } => {
                r.align();
                let start = (r.pos / 8) as usize;
                let hay = &self.input[start..r.end as usize];
                let found = (0..hay.len().saturating_sub(terminator.len() - 1))
                    .step_by(*unit)
                    .find(|&i| hay[i..].starts_with(terminator));
                match found {
                    Some(i) => (i as u64, terminator.len() as u64),
                    None => {
                        return Err(if !r.framed {
                            err(ErrorKind::UnexpectedEnd {
                                needed: terminator.len() as u64,
                                available: 0,
                            })
                            .at(r.end)
                        } else {
                            invalid(format!("no terminator {} before the region ends", Value::bytes(terminator.clone())))
                                .at(start as u64)
                        });
                    }
                }
            }
        };
        if size > self.limits.max_field_length.max(self.limits.max_input_size) {
            return Err(err(ErrorKind::Limit {
                limit: "max_input_size",
                max: self.limits.max_input_size,
                actual: size,
            }));
        }
        r.align();
        let region_start = r.pos / 8;
        let available = r.end - region_start.min(r.end);
        if size > available {
            return Err(if !r.framed {
                err(ErrorKind::UnexpectedEnd { needed: size, available }).at(region_start)
            } else {
                invalid(format!("a {size}-byte region does not fit the {available} bytes left in the enclosing region")).at(region_start)
            });
        }
        let mut sub = r.frame(size);
        let value = match (f, inner) {
            (CFrame::Padded { pad, .. }, Node::Bytes | Node::Str(_)) => {
                let raw = self.rest(&mut sub)?;
                let keep = raw.iter().rposition(|b| b != pad).map_or(0, |i| i + 1);
                let raw = raw.slice(..keep);
                match inner {
                    Node::Str(enc) => Value::Str(scalar::decode_text(&raw, *enc).map_err(|m| invalid(m).at(region_start))?),
                    _ => Value::Bytes(raw),
                }
            }
            _ => self.decode_node(inner, &mut sub, frame, index, order)?,
        };
        if sub.byte_pos() != sub.end {
            return Err(err(ErrorKind::RegionMismatch {
                expected: size,
                actual: sub.byte_pos() - region_start,
            })
            .at(region_start));
        }
        // The frame starts the value even when its region is empty
        // (an empty terminated string still occupies its terminator).
        if size + skip > 0 {
            r.first.get_or_insert(region_start * 8);
        }
        r.pos = (sub.end + skip) * 8;
        Ok(value)
    }

    fn decode_array(&mut self, element: &Node, count: &CCount, r: &mut Reader, frame: &Frame, order: Order) -> Result<Value, Error> {
        let limit = self.limits.max_collection_size;
        let check_count = |n: u64| -> Result<(), Error> {
            if n > limit {
                Err(err(ErrorKind::Limit {
                    limit: "max_collection_size",
                    max: limit,
                    actual: n,
                }))
            } else {
                Ok(())
            }
        };
        let exact = match count {
            CCount::Exact(e) => Some(self.eval_u64(e, frame, None, "the count")?),
            CCount::Prefix(p) => {
                let n = self.decode_node(p, r, frame, None, order)?;
                Some(to_u64(&n, "the count prefix").map_err(from_eval)?)
            }
            _ => None,
        };
        let mut items = Vec::new();
        if let Some(n) = exact {
            check_count(n)?;
            // Never allocate for more elements than the input can hold.
            items.reserve(n.min(r.remaining() + 1) as usize);
            for i in 0..n {
                let v = self.decode_node(element, r, frame, Some(i), order).map_err(|e| e.within(&format!("[{i}]")))?;
                items.push(v);
            }
            return Ok(Value::Array(items));
        }
        let mut i = 0u64;
        loop {
            if let CCount::Rest = count
                && r.at_end()
            {
                break;
            }
            check_count(i + 1)?;
            let before = r.pos;
            let v = self.decode_node(element, r, frame, Some(i), order).map_err(|e| e.within(&format!("[{i}]")))?;
            if r.pos == before && !matches!(count, CCount::Until(_)) {
                return Err(invalid("an array element read no data, so the array would never end").within(&format!("[{i}]")));
            }
            match count {
                CCount::Until(cond) => {
                    let scope = Scope {
                        it: Some(&v),
                        ..self.scope(frame, Some(i))
                    };
                    let stop = truth(&eval(cond, &scope).map_err(from_eval)?).map_err(from_eval)?;
                    items.push(v);
                    if stop {
                        break;
                    }
                    if r.pos == before {
                        return Err(invalid("an array element read no data, so the array would never end").within(&format!("[{i}]")));
                    }
                }
                CCount::Terminated(sentinel) => {
                    if values_equal(&v, sentinel) {
                        break;
                    }
                    items.push(v);
                }
                CCount::Rest => items.push(v),
                CCount::Exact(_) | CCount::Prefix(_) => unreachable!(),
            }
            i += 1;
        }
        Ok(Value::Array(items))
    }
}

pub(crate) fn byte_order_value(v: &Value) -> Result<ByteOrder, Error> {
    match v.as_str() {
        Some("little") => Ok(ByteOrder::Little),
        Some("big") => Ok(ByteOrder::Big),
        _ => Err(invalid(format!("a byte order is `little` or `big`, not {v}"))),
    }
}
