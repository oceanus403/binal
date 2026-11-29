//! Encoding: [`Value`]s to bytes, resolving layout as it goes.
//!
//! Fields are written in declaration order. Three things may not be
//! known when a field's turn comes, and each has one rule:
//!
//! * A **computed value** that depends on layout not yet written (the
//!   size of a later field, a checksum over later bytes) is reserved
//!   as zero bits of the field's fixed width and **backpatched** once
//!   its inputs are known. Patches are applied until none is left; one
//!   that never resolves is an error naming the field.
//! * A **position** (`at`) that cannot be evaluated yet -- typically
//!   because it is a computed `offsetof` of the field itself -- makes
//!   the field **allocated**: it is appended after everything else,
//!   in declaration order, and the position is then computed from
//!   where it landed.
//! * A **size or count** that depends on a backpatched value is not
//!   needed to write the data; it is **verified** after patching.
//!
//! Every computed value given in the input must equal the computed
//! one: the encoder checks it, it never overrides it silently.

use std::cell::RefCell;
use std::rc::Rc;

use bytes::Bytes;

use crate::compile::{Body, CCount, CExpr, CFrame, FieldPlan, MemberPlan, Node, Program, StructPlan, TypeId};
use crate::decode::{STACK_GROWTH, STACK_RED_ZONE, byte_order_value};
use crate::error::{Error, ErrorKind, Limits, Phase};
use crate::eval::{EvalError, EvalResult, Facts, eval, to_u64, truth, values_equal};
use crate::io::Writer;
use crate::scalar;
use crate::schema::{BitOrder, ByteOrder, IntType};
use crate::value::Value;

fn err(kind: ErrorKind) -> Error {
    Error::new(Phase::Encode, kind)
}

fn wrong(message: impl Into<String>) -> Error {
    err(ErrorKind::WrongValue(message.into()))
}

fn from_eval(e: EvalError) -> Error {
    match e {
        EvalError::Failed(kind) => err(kind),
        EvalError::Unresolved => err(ErrorKind::Unsupported(
            "this expression depends on a value that is only known after encoding".into(),
        )),
    }
}

/// A struct being encoded. Shared, because backpatches and allocated
/// fields complete it after its turn in the sequence has passed.
struct EFrame<'p> {
    values: Vec<Value>,
    /// Whether `values[slot]` is final. A computed field is unknown
    /// until it is computed.
    known: Vec<bool>,
    spans: Vec<Option<(u64, u64)>>,
    params: Vec<Value>,
    start: u64,
    /// `None` for the frame of a type alias, which has no fields.
    plan: Option<&'p StructPlan>,
}

type FrameRef<'p> = Rc<RefCell<EFrame<'p>>>;

impl<'p> EFrame<'p> {
    fn plan(&self) -> &'p StructPlan {
        self.plan.expect("only struct frames have fields")
    }
}

/// A reserved computed field, filled in once its value is known.
struct Patch<'p> {
    frame: FrameRef<'p>,
    slot: usize,
    start_bit: u64,
    bits: u64,
    bit_order: BitOrder,
    order: Option<ByteOrder>,
    applied: bool,
}

/// A positioned field whose position is decided by allocation.
struct Placement<'p> {
    frame: FrameRef<'p>,
    slot: usize,
    order: Option<ByteOrder>,
    bit_order: BitOrder,
}

/// A size, count, or position verified after patching.
struct Deferred<'p> {
    frame: FrameRef<'p>,
    expr: &'p CExpr,
    actual: Value,
    what: &'static str,
    path: String,
}

pub(crate) struct Encoder<'p> {
    prog: &'p Program,
    limits: Limits,
    pub w: Writer,
    depth: u32,
    patches: Vec<Patch<'p>>,
    placements: Vec<Placement<'p>>,
    deferred: Vec<Deferred<'p>>,
    /// The path of the field being encoded, for deferred errors.
    path: Vec<String>,
    /// Set once every byte is written: input-dependent expressions such
    /// as `rfind` then read the output, as a decoder would read it.
    finished: bool,
}

struct Scope<'a, 'p> {
    frame: &'a EFrame<'p>,
    enc: &'a Encoder<'p>,
    index: Option<u64>,
}

impl Facts for Scope<'_, '_> {
    fn field(&self, slot: usize) -> EvalResult<Value> {
        if self.frame.known[slot] { Ok(self.frame.values[slot].clone()) } else { Err(EvalError::Unresolved) }
    }
    fn param(&self, index: usize) -> Value {
        self.frame.params[index].clone()
    }
    fn it(&self) -> Option<&Value> {
        None
    }
    fn index(&self) -> Option<u64> {
        self.index
    }
    fn start(&self) -> u64 {
        self.frame.start
    }
    fn sizeof(&self, slot: usize) -> EvalResult<u64> {
        if let Some((s, e)) = self.frame.spans[slot] {
            return Ok(e.div_ceil(8) - s / 8);
        }
        // Not written yet: the size may still follow from the value.
        let field = &self.frame.plan().fields[slot];
        if self.frame.known[slot] && field.position.is_none() && field.align.is_none() {
            if let Some(bits) = self.enc.prog.value_bits(&field.node, &self.frame.values[slot]) {
                return Ok(bits.div_ceil(8));
            }
        }
        Err(EvalError::Unresolved)
    }
    fn offsetof(&self, slot: usize) -> EvalResult<u64> {
        self.frame.spans[slot].map(|(s, _)| s / 8).ok_or(EvalError::Unresolved)
    }
    fn bytesof(&self, slot: usize) -> EvalResult<Bytes> {
        let (s, e) = self.frame.spans[slot].ok_or(EvalError::Unresolved)?;
        // Bytes still waiting for a patch are not final.
        if self.enc.patches.iter().any(|p| !p.applied && p.start_bit < e && s < p.start_bit + p.bits) {
            return Err(EvalError::Unresolved);
        }
        Ok(Bytes::copy_from_slice(&self.enc.w.buf[(s / 8) as usize..e.div_ceil(8) as usize]))
    }
    fn input(&self) -> Option<&[u8]> {
        self.enc.finished.then_some(&self.enc.w.buf[..])
    }
    fn max_field_length(&self) -> u64 {
        self.enc.limits.max_field_length
    }
}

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

impl<'p> Encoder<'p> {
    pub fn new(prog: &'p Program, limits: Limits) -> Self {
        Self::with_writer(prog, limits, Writer::new(limits.max_input_size))
    }

    pub fn with_writer(prog: &'p Program, limits: Limits, w: Writer) -> Self {
        Encoder {
            prog,
            limits,
            w,
            depth: 0,
            patches: Vec::new(),
            placements: Vec::new(),
            deferred: Vec::new(),
            path: Vec::new(),
            finished: false,
        }
    }

    pub fn encode_root(&mut self, id: TypeId, args: Vec<Value>, value: &Value) -> Result<(), Error> {
        self.encode_type(id, args, value, Order(None))?;
        self.place_allocated()?;
        self.apply_patches()?;
        self.finished = true;
        self.verify_deferred()
    }

    fn eval(&self, e: &CExpr, frame: &FrameRef<'p>, index: Option<u64>) -> EvalResult<Value> {
        let f = frame.borrow();
        eval(e, &Scope { frame: &f, enc: self, index })
    }

    fn eval_now(&self, e: &CExpr, frame: &FrameRef<'p>, index: Option<u64>) -> Result<Value, Error> {
        self.eval(e, frame, index).map_err(from_eval)
    }

    fn encode_type(&mut self, id: TypeId, args: Vec<Value>, value: &Value, order: Order) -> Result<(), Error> {
        if self.depth >= self.limits.max_nesting_depth {
            return Err(err(ErrorKind::Limit {
                limit: "max_nesting_depth",
                max: self.limits.max_nesting_depth as u64,
                actual: self.depth as u64 + 1,
            }));
        }
        self.depth += 1;
        let prog = self.prog;
        let result = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || match &prog.types[id].body {
            Body::Struct(plan) => self.encode_struct(plan, args, value, order),
            Body::Alias(node) => {
                let frame = Rc::new(RefCell::new(EFrame {
                    values: Vec::new(),
                    known: Vec::new(),
                    spans: Vec::new(),
                    params: args,
                    start: self.w.byte_pos(),
                    plan: None,
                }));
                self.encode_node(node, value, &frame, None, order)
            }
            Body::Enum(_) => unreachable!("enums are encoded as Node::Enum"),
        });
        self.depth -= 1;
        result
    }

    fn encode_struct(&mut self, plan: &'p StructPlan, params: Vec<Value>, value: &Value, inherited: Order) -> Result<(), Error> {
        let Value::Struct(given) = value else {
            return Err(wrong(format!("expected a struct, found {}", value.kind())));
        };
        for (name, _) in given.iter() {
            if !plan.fields.iter().any(|f| !f.anonymous && &*f.name == name) {
                return Err(wrong(format!("the struct has no field `{name}`")));
            }
        }
        let n = plan.fields.len();
        let mut values = Vec::with_capacity(n);
        let mut known = Vec::with_capacity(n);
        for f in &plan.fields {
            let v = if f.anonymous { None } else { given.get(&f.name) };
            values.push(v.cloned().unwrap_or(Value::None));
            // A computed field is known once computed; a given value
            // for it is only checked against the computed one.
            known.push(f.value.is_none() && v.is_some());
        }
        let frame = Rc::new(RefCell::new(EFrame {
            values,
            known,
            spans: vec![None; n],
            params,
            start: self.w.byte_pos(),
            plan: Some(plan),
        }));
        let entry_bit_order = self.w.bit_order;
        let mut order = inherited;
        for member in &plan.members {
            match member {
                MemberPlan::ByteOrder(e) => order = Order(Some(byte_order_value(&self.eval_now(e, &frame, None)?)?)),
                MemberPlan::BitOrder(o) => self.w.set_bit_order(*o),
                MemberPlan::Let(slot, e) => {
                    let v = self.eval_now(e, &frame, None).map_err(|e| e.within(&plan.fields[*slot].name))?;
                    let mut f = frame.borrow_mut();
                    f.values[*slot] = v;
                    f.known[*slot] = true;
                }
                MemberPlan::Field(slot) => {
                    let field = &plan.fields[*slot];
                    self.path.push(field.name.to_string());
                    let result = self.encode_field(field, *slot, &frame, order);
                    self.path.pop();
                    result.map_err(|e| e.within(&field.name))?;
                }
            }
        }
        self.w.set_bit_order(entry_bit_order);
        // Checks that can be decided now are; the rest wait for patches.
        for (slot, field) in plan.fields.iter().enumerate() {
            for (check, text) in &field.checks {
                if frame.borrow().spans[slot].is_none() {
                    continue;
                }
                match self.eval(check, &frame, None) {
                    Ok(v) => {
                        if !truth(&v).map_err(from_eval)? {
                            return Err(err(ErrorKind::CheckFailed(text.clone())).within(&field.name));
                        }
                    }
                    Err(EvalError::Unresolved) => self.deferred.push(Deferred {
                        frame: frame.clone(),
                        expr: check,
                        actual: Value::Bool(true),
                        what: "check",
                        path: self.path_with(&field.name),
                    }),
                    Err(e) => return Err(from_eval(e).within(&field.name)),
                }
            }
        }
        Ok(())
    }

    fn path_with(&self, last: &str) -> String {
        let mut p = self.path.clone();
        p.push(last.to_string());
        p.join(".")
    }

    fn encode_field(&mut self, field: &'p FieldPlan, slot: usize, frame: &FrameRef<'p>, order: Order) -> Result<(), Error> {
        let present = match &field.condition {
            Some(cond) => truth(&self.eval_now(cond, frame, None)?).map_err(from_eval)?,
            None => true,
        };
        let given = frame.borrow().values[slot].clone();
        if !present {
            if !given.is_none() {
                return Err(wrong("the field's condition is false, so it must be absent (none), but a value was given"));
            }
            frame.borrow_mut().known[slot] = true;
            return Ok(());
        }
        if field.value.is_none() && given.is_none() {
            return Err(wrong("a value is required"));
        }
        if let Some(pos) = &field.position {
            match self.eval(pos, frame, None) {
                Ok(at) => {
                    let at = to_u64(&at, "the position").map_err(from_eval)?;
                    let (saved, saved_order) = (self.w.pos, self.w.bit_order);
                    self.w.pos = at * 8;
                    let result = self.write_field(field, slot, frame, order);
                    self.w.pos = saved;
                    self.w.bit_order = saved_order;
                    return result;
                }
                Err(EvalError::Unresolved) => {
                    self.placements.push(Placement {
                        frame: frame.clone(),
                        slot,
                        order: order.0,
                        bit_order: self.w.bit_order,
                    });
                    return Ok(());
                }
                Err(e) => return Err(from_eval(e)),
            }
        }
        self.write_field(field, slot, frame, order)
    }

    /// Align, then write the field's value (or reserve it) at the cursor.
    fn write_field(&mut self, field: &'p FieldPlan, slot: usize, frame: &FrameRef<'p>, order: Order) -> Result<(), Error> {
        if let Some(align) = &field.align {
            let n = to_u64(&self.eval_now(align, frame, None)?, "the alignment").map_err(from_eval)?;
            if n == 0 {
                return Err(wrong("the alignment is zero"));
            }
            self.w.align();
            let pad = (n - self.w.byte_pos() % n) % n;
            self.w.write_bytes(&vec![0; pad as usize])?;
        }
        if let Some(expr) = &field.value {
            match self.eval(expr, frame, None) {
                Ok(v) => self.set_computed(frame, slot, v)?,
                Err(EvalError::Unresolved) => {
                    let Some(bits) = self.prog.fixed_bits(&field.node) else {
                        return Err(err(ErrorKind::Unsupported(
                            "the computed value depends on later layout, so the field needs a fixed size to be reserved".into(),
                        )));
                    };
                    if !self.prog.starts_bit_packed(&field.node) {
                        self.w.align();
                    }
                    let start = self.w.pos;
                    self.reserve(bits)?;
                    self.patches.push(Patch {
                        frame: frame.clone(),
                        slot,
                        start_bit: start,
                        bits,
                        bit_order: self.w.bit_order,
                        order: order.0,
                        applied: false,
                    });
                    frame.borrow_mut().spans[slot] = Some((start, self.w.pos));
                    return Ok(());
                }
                Err(e) => return Err(from_eval(e)),
            }
        }
        let value = frame.borrow().values[slot].clone();
        let outer_first = self.w.first.take();
        let result = self.encode_node(&field.node, &value, frame, None, order);
        let start = self.w.first.unwrap_or(self.w.pos);
        self.w.first = outer_first.or(self.w.first);
        result?;
        frame.borrow_mut().spans[slot] = Some((start, self.w.pos));
        Ok(())
    }

    fn reserve(&mut self, bits: u64) -> Result<(), Error> {
        let mut remaining = bits;
        while remaining > 0 {
            let chunk = remaining.min(128) as u32;
            self.w.write_bits(0, chunk)?;
            remaining -= chunk as u64;
        }
        Ok(())
    }

    fn set_computed(&self, frame: &FrameRef<'p>, slot: usize, v: Value) -> Result<(), Error> {
        let mut f = frame.borrow_mut();
        let given = &f.values[slot];
        if !given.is_none() && !values_equal(given, &v) {
            return Err(err(ErrorKind::Mismatch {
                expected: v.to_string(),
                actual: format!("{given} (given)"),
            }));
        }
        f.values[slot] = v;
        f.known[slot] = true;
        Ok(())
    }

    fn defer(&mut self, frame: &FrameRef<'p>, expr: &'p CExpr, actual: Value, what: &'static str) {
        self.deferred.push(Deferred {
            frame: frame.clone(),
            expr,
            actual,
            what,
            path: self.path.join("."),
        });
    }

    fn encode_node(&mut self, node: &'p Node, value: &Value, frame: &FrameRef<'p>, index: Option<u64>, order: Order) -> Result<(), Error> {
        match node {
            Node::Int(t) => self.write_int(*t, value, order),
            Node::Bits { width, signed } => {
                let w = to_u64(&self.eval_now(width, frame, index)?, "the bit width").map_err(from_eval)?;
                if !(1..=128).contains(&w) {
                    return Err(wrong(format!("the bit width {w} is not between 1 and 128")));
                }
                let raw = scalar::int_to_raw(value, w as u32, *signed).ok_or_else(|| wrong(format!("{value} does not fit {w} bits")))?;
                self.w.write_bits(raw, w as u32)
            }
            Node::Float { format, byte_order } => {
                let v = match value {
                    Value::Float(v) => *v,
                    // An integer is accepted where it is exactly a float.
                    Value::Int(i) if i.unsigned_abs() <= 1 << 53 => *i as f64,
                    _ => return Err(wrong(format!("expected a float, found {}", value.kind()))),
                };
                let bytes = scalar::float_to_bytes(v, *format, order.get(*byte_order)?).map_err(wrong)?;
                self.w.write_bytes(&bytes)
            }
            Node::Bool => match value {
                Value::Bool(b) => self.w.write_bytes(&[*b as u8]),
                _ => Err(wrong(format!("expected a boolean, found {}", value.kind()))),
            },
            Node::Flag => match value {
                Value::Bool(b) => self.w.write_bits(*b as u128, 1),
                _ => Err(wrong(format!("expected a boolean, found {}", value.kind()))),
            },
            Node::VarInt(kind) => {
                let bytes = scalar::varint_encode(value, *kind).map_err(wrong)?;
                self.w.write_bytes(&bytes)
            }
            Node::Bytes => match value {
                Value::Bytes(b) => self.write_limited(b),
                _ => Err(wrong(format!("expected bytes, found {}", value.kind()))),
            },
            Node::Str(enc) => match value {
                Value::Str(s) => {
                    let bytes = scalar::encode_text(s, *enc).map_err(wrong)?;
                    self.write_limited(&bytes)
                }
                _ => Err(wrong(format!("expected a string, found {}", value.kind()))),
            },
            Node::Array { element, count } => self.encode_array(element, count, value, frame, order),
            Node::Type { id, args } => {
                let args = args.iter().map(|a| self.eval_now(a, frame, index)).collect::<Result<Vec<_>, _>>()?;
                self.encode_type(*id, args, value, order)
            }
            Node::Enum { id } => {
                let Body::Enum(plan) = &self.prog.types[*id].body else { unreachable!() };
                let raw = match value {
                    Value::Enum(e) => {
                        if let Some(name) = &e.variant
                            && !plan.variants.iter().any(|(n, v)| n == name && *v == e.value)
                        {
                            return Err(wrong(format!("`{name}` = {} is not a variant of `{}`", e.value, self.prog.types[*id].name)));
                        }
                        e.value
                    }
                    Value::Int(v) => *v,
                    Value::Str(name) => match plan.variants.iter().find(|(n, _)| &**n == name) {
                        Some((_, v)) => *v,
                        None => return Err(wrong(format!("`{name}` is not a variant of `{}`", self.prog.types[*id].name))),
                    },
                    other => return Err(wrong(format!("expected an enum value, found {}", other.kind()))),
                };
                if plan.value(raw).is_none() {
                    return Err(wrong(format!("{raw} is not a value of enum `{}`", self.prog.types[*id].name)));
                }
                self.write_int(plan.repr, &Value::Int(raw), order)
            }
            Node::Match { selector, arms } => {
                let key = self.eval_now(selector, frame, index)?;
                let arm = arms.iter().find(|(p, _)| p.as_ref().is_none_or(|p| values_equal(p, &key)));
                match arm {
                    Some((_, node)) => self.encode_node(node, value, frame, index, order),
                    None => Err(wrong(format!("no match arm for {key}"))),
                }
            }
            Node::Framed { inner, frame: f } => self.encode_framed(inner, f, value, frame, index, order),
        }
    }

    fn write_int(&mut self, t: IntType, value: &Value, order: Order) -> Result<(), Error> {
        let raw = scalar::int_to_raw(value, t.bits, t.signed).ok_or_else(|| {
            wrong(format!("{value} does not fit a{} {}-bit integer", if t.signed { " signed" } else { "n unsigned" }, t.bits))
        })?;
        if t.bits % 8 == 0 {
            let o = if t.bits == 8 { ByteOrder::Big } else { order.get(t.byte_order)? };
            self.w.write_bytes(&scalar::int_to_bytes(raw, t.bits as usize / 8, o))
        } else {
            self.w.write_bits(raw, t.bits)
        }
    }

    fn write_limited(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if bytes.len() as u64 > self.limits.max_field_length {
            return Err(err(ErrorKind::Limit {
                limit: "max_field_length",
                max: self.limits.max_field_length,
                actual: bytes.len() as u64,
            }));
        }
        self.w.write_bytes(bytes)
    }

    fn encode_framed(&mut self, inner: &'p Node, f: &'p CFrame, value: &Value, frame: &FrameRef<'p>, index: Option<u64>, order: Order) -> Result<(), Error> {
        match f {
            CFrame::Size(size) => {
                let size = self.eval(size, frame, index);
                self.w.align();
                let start = self.w.byte_pos();
                self.encode_node(inner, value, frame, index, order)?;
                self.w.align();
                let actual = self.w.byte_pos() - start;
                match size {
                    Ok(v) => {
                        let expected = to_u64(&v, "the size").map_err(from_eval)?;
                        if expected != actual {
                            return Err(err(ErrorKind::RegionMismatch { expected, actual }).at(start));
                        }
                    }
                    Err(EvalError::Unresolved) => {
                        let CFrame::Size(e) = f else { unreachable!() };
                        self.defer(frame, e, Value::Int(actual as i128), "size");
                    }
                    Err(e) => return Err(from_eval(e)),
                }
                Ok(())
            }
            CFrame::Padded { size, pad } => {
                let size = to_u64(&self.eval_now(size, frame, index)?, "the size").map_err(from_eval)?;
                let raw = match (inner, value) {
                    (Node::Bytes, Value::Bytes(b)) => b.to_vec(),
                    (Node::Str(enc), Value::Str(s)) => scalar::encode_text(s, *enc).map_err(wrong)?,
                    (Node::Str(_), v) => return Err(wrong(format!("expected a string, found {}", v.kind()))),
                    (_, v) => return Err(wrong(format!("expected bytes, found {}", v.kind()))),
                };
                if raw.len() as u64 > size {
                    return Err(wrong(format!("{} bytes do not fit the {size}-byte padded field", raw.len())));
                }
                if raw.last() == Some(pad) {
                    return Err(wrong(format!(
                        "the value ends with the pad byte {pad}, so decoding would strip it; it cannot round-trip"
                    )));
                }
                let mut out = raw;
                out.resize(size as usize, *pad);
                self.w.write_bytes(&out)
            }
            CFrame::Prefix(prefix) => {
                if let Some(bits) = self.prog.fixed_bits(prefix) {
                    // Reserve the prefix, write the data, then fill it in.
                    self.w.align();
                    let at = self.w.pos;
                    let saved_order = self.w.bit_order;
                    self.reserve(bits)?;
                    let start = self.w.byte_pos();
                    self.encode_node(inner, value, frame, index, order)?;
                    self.w.align();
                    let len = Value::Int((self.w.byte_pos() - start) as i128);
                    self.write_over(at, prefix, &len, saved_order, order, frame)
                } else {
                    // A varint prefix's width depends on the length:
                    // measure the data first, then write both.
                    let mut scratch = Encoder::new(self.prog, self.limits);
                    scratch.w.bit_order = self.w.bit_order;
                    scratch.encode_node(inner, value, frame, index, order)?;
                    scratch.apply_patches()?;
                    let len = Value::Int(scratch.w.buf.len() as i128);
                    self.encode_node(prefix, &len, frame, index, order)?;
                    let start = self.w.byte_pos();
                    self.encode_node(inner, value, frame, index, order)?;
                    self.w.align();
                    if self.w.byte_pos() - start != scratch.w.buf.len() as u64 {
                        return Err(err(ErrorKind::Unsupported(
                            "the data's size depends on its position, which a varint length prefix cannot accommodate".into(),
                        )));
                    }
                    Ok(())
                }
            }
            CFrame::Terminated { terminator, unit } => {
                self.w.align();
                let start = self.w.byte_pos() as usize;
                self.encode_node(inner, value, frame, index, order)?;
                self.w.align();
                let data = &self.w.buf[start..self.w.byte_pos() as usize];
                if (0..data.len()).step_by(*unit).any(|i| data[i..].starts_with(terminator)) {
                    return Err(wrong(format!("the value contains its terminator {}", Value::bytes(terminator.clone()))));
                }
                self.w.write_bytes(terminator)
            }
        }
    }

    fn encode_array(&mut self, element: &'p Node, count: &'p CCount, value: &Value, frame: &FrameRef<'p>, order: Order) -> Result<(), Error> {
        let Value::Array(items) = value else {
            return Err(wrong(format!("expected an array, found {}", value.kind())));
        };
        if items.len() as u64 > self.limits.max_collection_size {
            return Err(err(ErrorKind::Limit {
                limit: "max_collection_size",
                max: self.limits.max_collection_size,
                actual: items.len() as u64,
            }));
        }
        let n = Value::Int(items.len() as i128);
        match count {
            CCount::Exact(e) => match self.eval(e, frame, None) {
                Ok(v) => {
                    if !values_equal(&v, &n) {
                        return Err(wrong(format!("the array has {} elements, but its count is {v}", items.len())));
                    }
                }
                Err(EvalError::Unresolved) => self.defer(frame, e, n.clone(), "count"),
                Err(e) => return Err(from_eval(e)),
            },
            CCount::Prefix(p) => self.encode_node(p, &n, frame, None, order)?,
            CCount::Until(cond) => {
                if items.is_empty() {
                    return Err(wrong("an `until` array needs at least its final element"));
                }
                // Decoding stops at the first element the condition
                // accepts, so it must accept the last one and no other.
                for (i, item) in items.iter().enumerate() {
                    let stop = self.until_holds(cond, item, frame, i as u64)?;
                    let last = i + 1 == items.len();
                    if stop != last {
                        return Err(wrong(if last {
                            "the last element does not satisfy the array's `until` condition".to_string()
                        } else {
                            format!("element {i} satisfies the `until` condition, so decoding would stop there")
                        }));
                    }
                }
            }
            CCount::Terminated(sentinel) => {
                if let Some(i) = items.iter().position(|x| values_equal(x, sentinel)) {
                    return Err(wrong(format!("element {i} equals the array's terminator")));
                }
            }
            CCount::Rest => {}
        }
        for (i, item) in items.iter().enumerate() {
            self.encode_node(element, item, frame, Some(i as u64), order).map_err(|e| e.within(&format!("[{i}]")))?;
        }
        if let CCount::Terminated(sentinel) = count {
            self.encode_node(element, sentinel, frame, Some(items.len() as u64), order)?;
        }
        Ok(())
    }

    fn until_holds(&self, cond: &'p CExpr, item: &Value, frame: &FrameRef<'p>, i: u64) -> Result<bool, Error> {
        struct WithIt<'a, 'p> {
            inner: Scope<'a, 'p>,
            it: &'a Value,
        }
        impl Facts for WithIt<'_, '_> {
            fn field(&self, slot: usize) -> EvalResult<Value> {
                self.inner.field(slot)
            }
            fn param(&self, index: usize) -> Value {
                self.inner.param(index)
            }
            fn it(&self) -> Option<&Value> {
                Some(self.it)
            }
            fn index(&self) -> Option<u64> {
                self.inner.index()
            }
            fn start(&self) -> u64 {
                self.inner.start()
            }
            fn sizeof(&self, slot: usize) -> EvalResult<u64> {
                self.inner.sizeof(slot)
            }
            fn offsetof(&self, slot: usize) -> EvalResult<u64> {
                self.inner.offsetof(slot)
            }
            fn bytesof(&self, slot: usize) -> EvalResult<Bytes> {
                self.inner.bytesof(slot)
            }
            fn input(&self) -> Option<&[u8]> {
                None
            }
            fn max_field_length(&self) -> u64 {
                self.inner.max_field_length()
            }
        }
        let f = frame.borrow();
        let scope = WithIt {
            inner: Scope { frame: &f, enc: self, index: Some(i) },
            it: item,
        };
        truth(&eval(cond, &scope).map_err(from_eval)?).map_err(from_eval)
    }

    /// Write a fixed-width value over bits reserved at `at`.
    fn write_over(&mut self, at: u64, node: &'p Node, value: &Value, bit_order: BitOrder, order: Order, frame: &FrameRef<'p>) -> Result<(), Error> {
        let mut scratch = Encoder::new(self.prog, self.limits);
        scratch.w.bit_order = bit_order;
        scratch.w.pos = at % 8;
        scratch.encode_node(node, value, frame, None, order)?;
        let bits = scratch.w.pos - at % 8;
        // Copy the scratch bits over the reservation, bit by bit at the
        // edges and byte by byte in between.
        let src = &scratch.w.buf;
        for bit in 0..bits {
            let s = at % 8 + bit;
            let d = at + bit;
            let mask_of = |pos: u64| -> u8 {
                match bit_order {
                    BitOrder::Msb => 0x80 >> (pos % 8),
                    BitOrder::Lsb => 1 << (pos % 8),
                }
            };
            let set = src[(s / 8) as usize] & mask_of(s) != 0;
            let byte = &mut self.w.buf[(d / 8) as usize];
            if set {
                *byte |= mask_of(d);
            } else {
                *byte &= !mask_of(d);
            }
        }
        Ok(())
    }

    /// Append every allocated field after all data written so far.
    fn place_allocated(&mut self) -> Result<(), Error> {
        let mut next = 0;
        while next < self.placements.len() {
            let Placement { frame, slot, order, bit_order } = {
                let p = &self.placements[next];
                Placement {
                    frame: p.frame.clone(),
                    slot: p.slot,
                    order: p.order,
                    bit_order: p.bit_order,
                }
            };
            next += 1;
            let plan = frame.borrow().plan();
            let field = &plan.fields[slot];
            self.w.pos = self.w.buf.len() as u64 * 8;
            self.w.bit_order = bit_order;
            let at = self.w.pos / 8;
            self.write_field(field, slot, &frame, Order(order)).map_err(|e| e.within(&field.name))?;
            // The position must agree with where the field landed,
            // once every computed value is known.
            let actual = frame.borrow().spans[slot].map_or(at, |(s, _)| s / 8);
            let expr = field.position.as_ref().expect("placements are positioned fields");
            self.deferred.push(Deferred {
                frame: frame.clone(),
                expr,
                actual: Value::Int(actual as i128),
                what: "position",
                path: field.name.to_string(),
            });
        }
        Ok(())
    }

    fn apply_patches(&mut self) -> Result<(), Error> {
        loop {
            let mut progress = false;
            let mut pending = 0;
            for i in 0..self.patches.len() {
                if self.patches[i].applied {
                    continue;
                }
                let (frame, slot) = (self.patches[i].frame.clone(), self.patches[i].slot);
                let plan = frame.borrow().plan();
                let field = &plan.fields[slot];
                let expr = field.value.as_ref().expect("patches are computed fields");
                match self.eval(expr, &frame, None) {
                    Ok(v) => {
                        self.set_computed(&frame, slot, v.clone()).map_err(|e| e.within(&field.name))?;
                        let p = &self.patches[i];
                        let (at, bit_order, order) = (p.start_bit, p.bit_order, p.order);
                        self.write_over(at, &field.node, &v, bit_order, Order(order), &frame).map_err(|e| e.within(&field.name))?;
                        self.patches[i].applied = true;
                        progress = true;
                    }
                    Err(EvalError::Unresolved) => pending += 1,
                    Err(e) => return Err(from_eval(e).within(&field.name)),
                }
            }
            if pending == 0 {
                return Ok(());
            }
            if !progress {
                let names: Vec<String> = self
                    .patches
                    .iter()
                    .filter(|p| !p.applied)
                    .map(|p| p.frame.borrow().plan().fields[p.slot].name.to_string())
                    .collect();
                return Err(err(ErrorKind::Unsupported(format!(
                    "the computed values of {} depend on each other, so none can be computed first",
                    names.join(", ")
                ))));
            }
        }
    }

    fn verify_deferred(&mut self) -> Result<(), Error> {
        for d in &self.deferred {
            let v = self.eval(d.expr, &d.frame, None).map_err(|e| from_eval(e).within_path(&d.path))?;
            if !values_equal(&v, &d.actual) {
                let kind = if d.what == "check" {
                    ErrorKind::CheckFailed(String::from("a `where` condition"))
                } else {
                    ErrorKind::Mismatch {
                        expected: format!("{} {}", d.what, d.actual),
                        actual: format!("{} {v}", d.what),
                    }
                };
                return Err(err(kind).within_path(&d.path));
            }
        }
        Ok(())
    }
}

impl Error {
    fn within_path(mut self, path: &str) -> Self {
        if !path.is_empty() {
            self.path = if self.path.is_empty() { path.to_string() } else { format!("{path}.{}", self.path) };
        }
        self
    }
}
