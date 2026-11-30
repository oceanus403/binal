//! Decoding: bytes to [`Value`]s, by walking the compiled program.
//!
//! The input is the root address space; a `space` value opens another
//! over its bytes. Each struct reads its fields in order from a cursor;
//! a positioned field (`at`) reads from a copy of the cursor moved to
//! its position, leaving the sequential cursor where it was. A frame
//! bounds its value to a region, and the value must cover the whole
//! region. Decoded `bytes` share the input buffer.
//!
//! A reference does not read its object: it records where the object
//! is, and the object is read afterwards, on demand ([`Document`]). An
//! object is identified by its space, address, type, and arguments, so
//! references to one object share it and cycles are representable.
//! Reading objects one at a time, never recursively, is what lets a
//! reference chain be arbitrarily long or cyclic.

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use bytes::Bytes;

use crate::compile::{
    Body, CArg, CCount, CExpr, CFrame, CPiece, FieldPlan, GatherNode, MemberPlan, Node, Program,
    RefNode, SpaceRef, StructPlan, TypeId,
};
use crate::error::{Error, ErrorKind, Limits, Phase};
use crate::eval::{
    EvalError, EvalResult, Facts, Host, HostScope, eval, to_u64, truth, values_equal,
};
use crate::inspect::{Trace, Traced};
use crate::io::Reader;
use crate::scalar;
use crate::schema::{BitOrder, ByteOrder, Codec, VarIntKind};
use crate::value::{ObjectId, StructValue, Value};

pub(crate) const STACK_RED_ZONE: usize = 128 * 1024;
pub(crate) const STACK_GROWTH: usize = 4 * 1024 * 1024;

/// An object's identity apart from its arguments: (space, type, address).
type ObjectKey = (usize, TypeId, u64);

pub(crate) struct Decoder<'p> {
    prog: &'p Program,
    /// The bytes of every address space; 0 is the input.
    spaces: Vec<Bytes>,
    /// The space being read, and its bytes.
    space: usize,
    input: Bytes,
    limits: Limits,
    depth: u32,
    /// The furthest byte any read reached, per space.
    extents: Vec<u64>,
    host: Option<Arc<dyn Host>>,
    /// Positioned reads in progress, to reject cyclic positioning.
    in_flight: Vec<(usize, u64)>,
    /// The space a `space` node just opened, for its field to record.
    last_space: Option<usize>,
    objects: Vec<Slot>,
    /// Where each field of the root struct was read, as (name, start
    /// bit, end bit): for errors a binding reports against the input.
    pub root_spans: Vec<(Arc<str>, u64, u64)>,
    /// Objects by (space, type, address), each with its arguments.
    memo: HashMap<ObjectKey, Vec<(Vec<Value>, usize)>>,
    /// Where in the value being read the decoder is: which object (or
    /// the root) and the field/element path within it.
    owner: Owner,
    path: Vec<Seg>,
    /// Each space's identity, and its bytes as stored (before its codec).
    space_keys: Vec<SpaceKey>,
    stored: Vec<Bytes>,
    /// Where each positioned field was read: (start, size) in bytes, by
    /// its value path.
    positions: HashMap<SpaceKey, (u64, u64)>,
    /// Varints stored in a longer form than needed, by value path. Kept
    /// only for a document, to encode them as they were.
    pub long_varints: Option<HashMap<SpaceKey, Vec<(Value, Bytes)>>>,
    /// Where every field was read, when the input is inspected.
    pub trace: Option<Box<Trace>>,
}

/// What a value path is relative to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Owner {
    Root,
    /// An object of the document, by canonical id.
    Object(usize),
    /// A value that did not come from a document (encoding only).
    Fresh,
}

/// One step of a value path: a struct slot or an array element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Seg {
    Field(u32),
    Index(u64),
}

/// A space's identity: the value it belongs to and the path to it.
/// Stable under relocation and independent of reading order.
pub(crate) type SpaceKey = (Owner, Vec<Seg>);

/// A handle to an address space that may not have been read yet: a
/// `space` field fills it when its turn comes.
pub(crate) type SpaceCell = Rc<Cell<Option<usize>>>;

/// Values and space handles for a type's parameters.
#[derive(Default)]
pub(crate) struct Args {
    values: Vec<Value>,
    spaces: Vec<Option<SpaceCell>>,
}

impl Args {
    pub fn values(values: Vec<Value>) -> Self {
        Args {
            values,
            spaces: Vec::new(),
        }
    }
}

enum Where {
    Space(usize),
    Cell(SpaceCell),
}

/// What is known about an object a reference points to.
struct Pending {
    target: TypeId,
    args: Args,
    space: Where,
    address: u64,
    order: Option<ByteOrder>,
    bit_order: BitOrder,
}

enum Slot {
    Pending(Pending),
    /// Being read: a reference to it now would read it inside itself.
    Reading,
    /// Its read failed, with this error, which every later access gets.
    Failed(Error),
    /// Another reference to an object already known by `id`.
    Alias(usize),
    Done(Object),
}

/// An object read through references.
#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    pub value: Value,
    /// The object's type.
    pub type_name: Arc<str>,
    /// The address space it is in (0 is the input).
    pub space: usize,
    pub address: u64,
    /// Bytes from `address` to the end of what the object read.
    pub size: u64,
}

fn err(kind: ErrorKind) -> Error {
    Error::new(Phase::Decode, kind)
}

fn invalid(message: impl Into<String>) -> Error {
    err(ErrorKind::Invalid(message.into()))
}

const UNRESOLVED: &str = "an expression reads a field that is not read yet";

fn from_eval(e: EvalError) -> Error {
    match e {
        EvalError::Failed(kind) => err(kind),
        EvalError::Unresolved => err(ErrorKind::Unsupported(UNRESOLVED.into())),
    }
}

/// The values and layout of the struct being decoded.
pub(crate) struct Frame {
    values: Vec<Value>,
    /// Bit range of each field that has been read.
    spans: Vec<Option<(u64, u64)>>,
    params: Vec<Value>,
    space_params: Vec<Option<SpaceCell>>,
    /// Handles of the struct's `space` fields, by slot.
    space_cells: Vec<(usize, SpaceCell)>,
    start: u64,
    /// The address space the struct is read from.
    space: usize,
    /// The cursor's byte position before the member being read.
    cursor: u64,
    /// The size of each gathered space read: what `sizeof` gives for it.
    gathered: Vec<(usize, u64)>,
    /// Slot and parameter names, and how many slots have been reached,
    /// for the scope a host function sees.
    names: Option<Arc<[Arc<str>]>>,
    param_names: Arc<[Arc<str>]>,
    reached: usize,
}

impl Frame {
    fn new(
        n: usize,
        args: Args,
        start: u64,
        space: usize,
        space_slots: &[usize],
        names: Option<Arc<[Arc<str>]>>,
        param_names: Arc<[Arc<str>]>,
    ) -> Self {
        Frame {
            names,
            param_names,
            reached: 0,
            values: vec![Value::None; n],
            spans: vec![None; n],
            params: args.values,
            space_params: args.spaces,
            space_cells: space_slots
                .iter()
                .map(|&s| (s, Rc::new(Cell::new(None))))
                .collect(),
            start,
            space,
            cursor: start,
            gathered: Vec::new(),
        }
    }

    fn space_cell(&self, r: SpaceRef) -> SpaceCell {
        match r {
            SpaceRef::Field(slot) => self
                .space_cells
                .iter()
                .find(|(s, _)| *s == slot)
                .expect("space slots are planned")
                .1
                .clone(),
            SpaceRef::Param(i) => self
                .space_params
                .get(i)
                .cloned()
                .flatten()
                .expect("space arguments are supplied"),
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
    host: Option<&'a dyn Host>,
}

impl Facts for Scope<'_> {
    fn host(&self) -> Option<(&dyn Host, HostScope)> {
        let host = self.host?;
        let mut values = Vec::new();
        if let Some(names) = &self.frame.names {
            for (slot, name) in names.iter().enumerate().take(self.frame.reached) {
                values.push((name.clone(), self.frame.values[slot].clone()));
            }
        }
        for (name, value) in self.frame.param_names.iter().zip(&self.frame.params) {
            values.push((name.clone(), value.clone()));
        }
        Some((host, HostScope { values, it: None }))
    }
    fn field(&self, slot: usize) -> EvalResult<&Value> {
        // A field not read yet is not known; it is not "absent".
        if slot >= self.frame.reached {
            return Err(EvalError::Unresolved);
        }
        Ok(&self.frame.values[slot])
    }
    fn param(&self, index: usize) -> &Value {
        &self.frame.params[index]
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
    fn here(&self) -> u64 {
        self.frame.cursor
    }
    fn sizeof(&self, slot: usize) -> EvalResult<u64> {
        if let Some((_, size)) = self.frame.gathered.iter().find(|(s, _)| *s == slot) {
            return Ok(*size);
        }
        let (s, e) = self.span(slot)?;
        Ok(e.div_ceil(8) - s / 8)
    }
    fn offsetof(&self, slot: usize) -> EvalResult<u64> {
        Ok(self.span(slot)?.0 / 8)
    }
    fn bytesof(&self, slot: usize) -> EvalResult<Bytes> {
        let (s, e) = self.span(slot)?;
        Ok(Bytes::copy_from_slice(
            &self.input[(s / 8) as usize..e.div_ceil(8) as usize],
        ))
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
        if slot >= self.frame.reached {
            return Err(EvalError::Unresolved);
        }
        self.frame.spans[slot].ok_or(EvalError::Failed(ErrorKind::Invalid(
            "the field is absent, so it has no size or position".into(),
        )))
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

/// Converts the bytes of one scalar array element to its value.
type ScalarConvert<'a> = &'a dyn Fn(&[u8], ByteOrder) -> Value;

/// Whether a value is or may contain a reference.
fn may_hold_refs(v: &Value) -> bool {
    matches!(v, Value::Ref(_) | Value::Array(_) | Value::Struct(_))
}

impl<'p> Decoder<'p> {
    pub fn new(prog: &'p Program, input: Bytes, limits: Limits) -> Self {
        let root_input = input.clone();
        Decoder {
            prog,
            spaces: vec![input.clone()],
            space: 0,
            input,
            limits,
            depth: 0,
            host: None,
            extents: vec![0],
            in_flight: Vec::new(),
            last_space: None,
            objects: Vec::new(),
            memo: HashMap::new(),
            root_spans: Vec::new(),
            owner: Owner::Root,
            path: Vec::new(),
            space_keys: vec![(Owner::Root, Vec::new())],
            stored: vec![root_input],
            positions: HashMap::new(),
            long_varints: None,
            trace: None,
        }
    }

    pub fn positions(&self) -> &HashMap<SpaceKey, (u64, u64)> {
        &self.positions
    }

    pub fn with_host(mut self, host: Option<Arc<dyn Host>>) -> Self {
        self.host = host;
        self
    }

    /// How far into a space its values and objects were read.
    pub fn space_extent(&self, id: usize) -> u64 {
        self.extents[id]
    }

    pub fn space_count(&self) -> usize {
        self.spaces.len()
    }

    pub fn space_key(&self, id: usize) -> &SpaceKey {
        &self.space_keys[id]
    }

    /// A space's contents, and its bytes as stored before its codec.
    pub fn space_bytes(&self, id: usize) -> (&Bytes, &Bytes) {
        (&self.spaces[id], &self.stored[id])
    }

    /// Read the root value; objects it refers to are read on demand.
    pub fn decode_root(&mut self, id: TypeId, args: Vec<Value>) -> Result<Value, Error> {
        if self.input.len() as u64 > self.limits.max_input_size {
            return Err(err(ErrorKind::Limit {
                limit: "max_input_size",
                max: self.limits.max_input_size,
                actual: self.input.len() as u64,
            }));
        }
        let mut reader = Reader::new(self.input.len() as u64);
        let value = self.decode_type(id, Args::values(args), &mut reader, Order(None))?;
        self.extents[0] = self.extents[0].max(reader.byte_pos());
        Ok(value)
    }

    /// How far into the input the root value and every object read so
    /// far extend.
    pub fn extent(&self) -> u64 {
        self.extents[0]
    }

    fn scope<'a>(&'a self, frame: &'a Frame, index: Option<u64>) -> Scope<'a> {
        Scope {
            frame,
            input: &self.spaces[frame.space],
            it: None,
            index,
            limits: &self.limits,
            host: self.host.as_deref(),
        }
    }

    fn eval_args(&self, args: &[CArg], frame: &Frame, index: Option<u64>) -> Result<Args, Error> {
        let mut out = Args::default();
        for a in args {
            match a {
                CArg::Value(e) => {
                    out.values.push(self.eval(e, frame, index)?);
                    out.spaces.push(None);
                }
                CArg::Space(r) => {
                    out.values.push(Value::None);
                    out.spaces.push(Some(frame.space_cell(*r)));
                }
            }
        }
        Ok(out)
    }

    fn eval(&self, e: &CExpr, frame: &Frame, index: Option<u64>) -> Result<Value, Error> {
        eval(e, &self.scope(frame, index)).map_err(from_eval)
    }

    fn eval_u64(
        &self,
        e: &CExpr,
        frame: &Frame,
        index: Option<u64>,
        what: &str,
    ) -> Result<u64, Error> {
        let v = self.eval(e, frame, index)?;
        to_u64(&v, what).map_err(from_eval)
    }

    fn decode_type(
        &mut self,
        id: TypeId,
        args: Args,
        r: &mut Reader,
        order: Order,
    ) -> Result<Value, Error> {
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
        let result = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
            match &prog.types[id].body {
                Body::Struct(plan) => self.decode_struct(id, plan, args, r, order),
                Body::Alias(node) => {
                    let frame = Frame::new(
                        0,
                        args,
                        r.byte_pos(),
                        self.space,
                        &[],
                        None,
                        prog.types[id].param_names.clone(),
                    );
                    self.decode_node(node, r, &frame, None, order)
                }
                Body::Enum(_) => unreachable!("enums are decoded as Node::Enum"),
            }
        });
        self.depth -= 1;
        result
    }

    fn decode_struct(
        &mut self,
        id: TypeId,
        plan: &StructPlan,
        args: Args,
        r: &mut Reader,
        inherited: Order,
    ) -> Result<Value, Error> {
        let entry_bit_order = r.bit_order;
        let ty = &self.prog.types[id];
        let mut frame = Frame::new(
            plan.fields.len(),
            args,
            r.byte_pos(),
            self.space,
            &plan.space_slots,
            Some(plan.names.clone()),
            ty.param_names.clone(),
        );
        let mut order = inherited;
        let mut pending = Vec::new();
        for member in &plan.members {
            frame.cursor = r.byte_pos();
            match member {
                MemberPlan::ByteOrder(e) => {
                    order = Order(Some(byte_order_value(&self.eval(e, &frame, None)?)?));
                }
                MemberPlan::BitOrder(o) => r.set_bit_order(*o),
                MemberPlan::Seek(e) => {
                    let at = self.eval_u64(e, &frame, None, "the seek position")?;
                    if at > self.input.len() as u64 {
                        return Err(invalid(format!(
                            "seek position {at} is past the end of the {}-byte input",
                            self.input.len()
                        )));
                    }
                    r.align();
                    r.pos = at * 8;
                }
                MemberPlan::Let(slot, e) => {
                    let v = self
                        .eval(e, &frame, None)
                        .map_err(|e| e.within(&plan.fields[*slot].name))?;
                    frame.values[*slot] = v;
                    frame.reached = slot + 1;
                }
                MemberPlan::Field(slot) => {
                    let field = &plan.fields[*slot];
                    let traced = self.trace_field(id, *slot, field, r);
                    let result = self.decode_field(field, *slot, &mut frame, r, order);
                    if self.trace.is_some() {
                        self.traced_field(traced, *slot, &frame, result.as_ref().err(), r);
                    }
                    result.map_err(|e| e.within(&field.name))?;
                    // Fail as soon as a constant or check is wrong, not at
                    // the end of the struct.
                    if (field.value.is_some() || !field.checks.is_empty())
                        && !self.try_verify(field, *slot, &frame).map_err(|e| {
                            self.trace_failure(id, *slot, field, &frame);
                            e.within(&field.name)
                        })?
                    {
                        pending.push(*slot);
                    }
                }
            }
        }
        r.set_bit_order(entry_bit_order);
        // What could not be verified when its field was read can be now.
        frame.reached = plan.fields.len();
        for slot in pending {
            let field = &plan.fields[slot];
            self.verify_field(field, slot, &frame).map_err(|e| {
                self.trace_failure(id, slot, field, &frame);
                e.within(&field.name)
            })?;
        }
        if self.depth == 1 && self.owner == Owner::Root && self.space == 0 {
            self.root_spans = plan
                .fields
                .iter()
                .zip(&frame.spans)
                .filter_map(|(f, s)| s.map(|(a, b)| (f.name.clone(), a, b)))
                .collect();
        }
        let mut out = StructValue::with_capacity(plan.fields.len());
        out.set_type(self.prog.types[id].name.clone());
        for (field, value) in plan.fields.iter().zip(frame.values) {
            if !field.anonymous {
                out.push(field.name.clone(), value);
            }
        }
        Ok(Value::from(out))
    }

    /// Record that a field is about to be read; returns its place in
    /// the record.
    fn trace_field(
        &mut self,
        ty: TypeId,
        slot: usize,
        field: &FieldPlan,
        r: &Reader,
    ) -> Option<usize> {
        let limit = self.limits.max_collection_size;
        let space = self.space;
        let trace = self.trace.as_mut()?;
        trace.trail.push(field.name.clone());
        if trace.fields.len() as u64 >= limit {
            trace.truncated = true;
            return None;
        }
        trace.fields.push(Traced {
            path: trace.path(),
            ty,
            slot,
            space,
            start_bit: r.pos,
            end_bit: r.pos,
            value: None,
        });
        Some(trace.fields.len() - 1)
    }

    /// Complete the record of a field that was read, is absent, or failed.
    fn traced_field(
        &mut self,
        at: Option<usize>,
        slot: usize,
        frame: &Frame,
        error: Option<&Error>,
        r: &Reader,
    ) {
        let Some(trace) = &mut self.trace else {
            return;
        };
        trace.trail.pop();
        let Some(at) = at else { return };
        if let Some(e) = error {
            let mut field = trace.fields.remove(at);
            // The innermost field that failed is the one to report.
            if trace.failed.is_none() && trace.broken.get_mut().is_none() {
                let start = e.offset.map_or(field.start_bit, |o| o.saturating_mul(8));
                let length = match e.kind {
                    ErrorKind::UnexpectedEnd { available, .. } => available.saturating_mul(8),
                    _ => 0,
                };
                field.start_bit = start;
                let end = start.saturating_add(length.max(8)).max(r.pos);
                trace.failed = Some((field, end));
            }
            return;
        }
        match frame.spans[slot] {
            Some((start, end)) => {
                let field = &mut trace.fields[at];
                (field.start_bit, field.end_bit) = (start, end);
                let value = &frame.values[slot];
                if !matches!(value, Value::Struct(_) | Value::Array(_)) {
                    field.value = Some(value.clone());
                }
            }
            None => {
                trace.fields.remove(at);
            }
        }
    }

    /// Record that a field's value broke one of its rules.
    fn trace_failure(&self, ty: TypeId, slot: usize, field: &FieldPlan, frame: &Frame) {
        let Some(trace) = &self.trace else {
            return;
        };
        let mut failed = trace.broken.borrow_mut();
        if failed.is_none() {
            let (start_bit, end_bit) = frame.spans[slot].unwrap_or_default();
            let mut path = trace.path();
            if !path.is_empty() {
                path.push('.');
            }
            path.push_str(&field.name);
            *failed = Some((
                Traced {
                    path,
                    ty,
                    slot,
                    space: frame.space,
                    start_bit,
                    end_bit,
                    value: None,
                },
                end_bit,
            ));
        }
    }

    fn decode_field(
        &mut self,
        field: &FieldPlan,
        slot: usize,
        frame: &mut Frame,
        r: &mut Reader,
        order: Order,
    ) -> Result<(), Error> {
        self.path.push(Seg::Field(slot as u32));
        let result = self.decode_field_at(field, slot, frame, r, order);
        self.path.pop();
        frame.reached = slot + 1;
        result
    }

    fn decode_field_at(
        &mut self,
        field: &FieldPlan,
        slot: usize,
        frame: &mut Frame,
        r: &mut Reader,
        order: Order,
    ) -> Result<(), Error> {
        if let Some(cond) = &field.condition {
            let present = truth(&self.eval(cond, frame, None)?).map_err(from_eval)?;
            if !present {
                return Ok(());
            }
        }
        if let Node::Gather(g) = &field.node {
            let (value, size) = self.decode_gather(g, frame, r, order)?;
            frame.values[slot] = value;
            frame.spans[slot] = Some((r.pos, r.pos));
            frame.gathered.push((slot, size));
            return Ok(());
        }
        let mut cursor = match &field.position {
            Some(pos) => {
                let at = self.eval_u64(pos, frame, None, "the position")?;
                if at > self.input.len() as u64 {
                    return Err(invalid(format!(
                        "position {at} is past the end of the {}-byte input",
                        self.input.len()
                    )));
                }
                let key = (field as *const FieldPlan as usize, at);
                if self.in_flight.contains(&key) {
                    return Err(invalid(format!(
                        "cyclic reference: this field is already being read at position {at}"
                    ))
                    .at(at));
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
            self.extents[self.space] = self.extents[self.space].max(c.byte_pos());
        }
        let (value, start, end) = result?;
        if cursor.is_some() {
            self.positions.insert(
                (self.owner, self.path.clone()),
                (start / 8, end.div_ceil(8) - start / 8),
            );
        }
        if let Some(sid) = self.last_space.take()
            && let Some((_, cell)) = frame.space_cells.iter().find(|(s, _)| *s == slot)
        {
            cell.set(Some(sid));
        }
        frame.values[slot] = value;
        frame.spans[slot] = Some((start, end));
        Ok(())
    }

    /// Verify a field's computed value and checks now if what they read
    /// is known; returns false when they must wait for later fields.
    fn try_verify(&self, field: &FieldPlan, slot: usize, frame: &Frame) -> Result<bool, Error> {
        match self.verify_field(field, slot, frame) {
            Err(e) if e.kind == ErrorKind::Unsupported(UNRESOLVED.into()) => Ok(false),
            other => other.map(|()| true),
        }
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

    fn decode_node(
        &mut self,
        node: &Node,
        r: &mut Reader,
        frame: &Frame,
        index: Option<u64>,
        order: Order,
    ) -> Result<Value, Error> {
        let at = r.byte_pos();
        Ok(match node {
            Node::Int(t) => {
                if t.bits % 8 == 0 {
                    let o = if t.bits == 8 {
                        ByteOrder::Big
                    } else {
                        order.get(t.byte_order)?
                    };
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
                    return Err(invalid(format!(
                        "the bit width {w} is not between 1 and 128"
                    )));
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
                    b => {
                        return Err(err(ErrorKind::Mismatch {
                            expected: "a bool byte, 0 or 1".into(),
                            actual: b.to_string(),
                        })
                        .at(at));
                    }
                }
            }
            Node::Flag => Value::Bool(r.read_bits(&self.input, 1)? == 1),
            Node::VarInt(kind) => {
                r.align();
                let start = (r.pos / 8) as usize;
                let window = &self.input[start..r.end as usize];
                match scalar::varint_decode(window, *kind, self.limits.max_varint_bytes)
                    .map_err(|m| invalid(m).at(at))?
                {
                    Some((v, len)) => {
                        r.take(len as u64)?;
                        if len > 1
                            && let Some(long) = &mut self.long_varints
                            && scalar::varint_encode(&v, *kind).is_ok_and(|b| b.len() != len)
                        {
                            long.entry((self.owner, self.path.clone()))
                                .or_default()
                                .push((v.clone(), self.input.slice(start..start + len)));
                        }
                        v
                    }
                    None => {
                        let needed = if *kind == VarIntKind::Sqlite {
                            9
                        } else {
                            window.len() as u64 + 1
                        };
                        return Err(if r.framed {
                            invalid("a varint runs past the end of its region").at(at)
                        } else {
                            r.short(needed)
                        });
                    }
                }
            }
            Node::Bytes => Value::bytes(self.rest(r)?),
            Node::Str(enc) => {
                let raw = self.rest(r)?;
                Value::str(scalar::decode_text(&raw, *enc).map_err(|m| invalid(m).at(at))?)
            }
            Node::Array { element, count } => self.decode_array(element, count, r, frame, order)?,
            Node::Type { id, args } => {
                let args = self.eval_args(args, frame, index)?;
                self.decode_type(*id, args, r, order)?
            }
            Node::Space { codec, inner } => {
                self.decode_space(*codec, inner, r, frame, index, order)?
            }
            Node::Ref(node) => self.decode_ref(node, r, frame, index, order)?,
            Node::Gather(_) => {
                unreachable!("a gathered space is a field's whole type, read by its field")
            }
            Node::Either(arms) => self.decode_either(arms, r, frame, index, order)?,
            Node::Host { codec, storage } => {
                let stored = self.decode_node(storage, r, frame, index, order)?;
                let scope = self.scope(frame, index);
                let Some((host, hs)) = scope.host() else {
                    return Err(err(ErrorKind::Unsupported(
                        "the schema uses host conversions, and no host was given".into(),
                    )));
                };
                host.decode(*codec, stored, &hs)
                    .map_err(|m| invalid(m).at(at))?
            }
            Node::Enum { id } => {
                let Body::Enum(plan) = &self.prog.types[*id].body else {
                    unreachable!()
                };
                let raw = if plan.packed {
                    scalar::int_from_raw(
                        r.read_bits(&self.input, plan.repr.bits)?,
                        plan.repr.bits,
                        plan.repr.signed,
                    )
                } else {
                    self.decode_node(&Node::Int(plan.repr), r, frame, index, order)?
                };
                let raw = raw.as_int().expect("enum representations fit i128");
                match plan.value(raw) {
                    Some(mut e) => {
                        e.ty = Some(self.prog.types[*id].name.clone());
                        Value::Enum(Box::new(e))
                    }
                    None => {
                        return Err(invalid(format!(
                            "{raw} is not a value of enum `{}`",
                            self.prog.types[*id].name
                        ))
                        .at(at));
                    }
                }
            }
            Node::Match { selector, arms } => {
                let key = self.eval(selector, frame, index)?;
                let arm = arms
                    .iter()
                    .find(|(p, _)| p.as_ref().is_none_or(|p| values_equal(p, &key)));
                match arm {
                    Some((_, node)) => self.decode_node(node, r, frame, index, order)?,
                    None => return Err(invalid(format!("no match arm for {key}")).at(at)),
                }
            }
            Node::Framed { inner, frame: f } => {
                self.decode_framed(inner, f, r, frame, index, order)?
            }
        })
    }

    /// Open an address space over the rest of the region and read
    /// `inner` in it.
    fn decode_space(
        &mut self,
        codec: Option<Codec>,
        inner: &Node,
        r: &mut Reader,
        frame: &Frame,
        index: Option<u64>,
        order: Order,
    ) -> Result<Value, Error> {
        let at = r.byte_pos();
        let raw = self.rest(r)?;
        let data = match codec {
            None => raw,
            Some(codec) => Bytes::from(
                crate::codec::decode(codec, &raw, self.limits.max_input_size)
                    .map_err(|m| invalid(m).at(at))?,
            ),
        };
        let id = self.spaces.len();
        self.spaces.push(data.clone());
        self.stored.push(raw_stored(&self.input, at, r.byte_pos()));
        self.space_keys.push((self.owner, self.path.clone()));
        self.extents.push(0);
        let outer = (std::mem::replace(&mut self.input, data), self.space);
        self.space = id;
        let mut sub = Reader::new(self.input.len() as u64);
        sub.bit_order = r.bit_order;
        let result = self.decode_node(inner, &mut sub, frame, index, order);
        self.space = outer.1;
        self.input = outer.0;
        let value = result?;
        // Like the input, a space may hold bytes no field describes (and
        // objects read later): they are data the schema does not model.
        self.extents[id] = self.extents[id].max(sub.byte_pos());
        self.last_space = Some(id);
        Ok(value)
    }

    /// Assemble a gathered space from its pieces and read its value.
    /// Chained pieces are read one object at a time, so a chain of any
    /// length does not recurse.
    fn decode_gather(
        &mut self,
        g: &GatherNode,
        frame: &Frame,
        r: &Reader,
        order: Order,
    ) -> Result<(Value, u64), Error> {
        let mut data = Vec::new();
        let limit = self.limits.max_input_size;
        let mut push = |bytes: &[u8]| -> Result<(), Error> {
            if (data.len() + bytes.len()) as u64 > limit {
                return Err(err(ErrorKind::Limit {
                    limit: "max_input_size",
                    max: limit,
                    actual: (data.len() + bytes.len()) as u64,
                }));
            }
            data.extend_from_slice(bytes);
            Ok(())
        };
        for piece in &g.pieces {
            match piece {
                CPiece::Field(slot) => match &frame.values[*slot] {
                    Value::Bytes(b) => push(b)?,
                    Value::None => {}
                    other => {
                        return Err(invalid(format!("a piece is bytes, not {}", other.kind())));
                    }
                },
                CPiece::Follow {
                    slot,
                    content,
                    next,
                    ..
                } => {
                    let mut link = frame.values[*slot].clone();
                    let mut seen = std::collections::HashSet::new();
                    while let Value::Ref(ObjectId(id)) = link {
                        let id = self.resolve(id)?;
                        if !seen.insert(id) || seen.len() as u64 > self.limits.max_collection_size {
                            return Err(invalid("the chain of pieces loops back on itself"));
                        }
                        let object = &self.object(id).expect("resolved").value;
                        match object.get(content) {
                            Some(Value::Bytes(b)) => push(b)?,
                            _ => {
                                return Err(invalid(format!(
                                    "a chained piece has no `{content}` bytes"
                                )));
                            }
                        }
                        link = object.get(next).cloned().unwrap_or(Value::None);
                    }
                }
            }
        }
        let size = data.len() as u64;
        let at = r.byte_pos();
        let stored = Bytes::from(data);
        let data = match g.codec {
            None => stored.clone(),
            Some(codec) => Bytes::from(
                crate::codec::decode(codec, &stored, self.limits.max_input_size)
                    .map_err(|m| invalid(m).at(at))?,
            ),
        };
        let args = self.eval_args(&g.args, frame, None)?;
        let id = self.spaces.len();
        self.spaces.push(data.clone());
        self.stored.push(stored);
        self.space_keys.push((self.owner, self.path.clone()));
        self.extents.push(0);
        let outer = (std::mem::replace(&mut self.input, data), self.space);
        self.space = id;
        let mut sub = Reader::new(self.input.len() as u64);
        sub.bit_order = r.bit_order;
        let result = self.decode_type(g.target, args, &mut sub, order);
        self.space = outer.1;
        self.input = outer.0;
        let value = result?;
        self.extents[id] = self.extents[id].max(sub.byte_pos());
        Ok((value, size))
    }

    /// The first alternative that decodes. A failed attempt leaves no
    /// trace: the cursor, objects, and spaces are restored.
    fn decode_either(
        &mut self,
        arms: &[Node],
        r: &mut Reader,
        frame: &Frame,
        index: Option<u64>,
        order: Order,
    ) -> Result<Value, Error> {
        let mut last = None;
        for arm in arms {
            let saved = (*r, self.objects.len(), self.spaces.len());
            let traced = self.trace.as_ref().map(|t| (t.fields.len(), t.trail.len()));
            match self.decode_node(arm, r, frame, index, order) {
                Ok(v) => return Ok(v),
                Err(e) => {
                    *r = saved.0;
                    self.objects.truncate(saved.1);
                    self.spaces.truncate(saved.2);
                    self.stored.truncate(saved.2);
                    self.space_keys.truncate(saved.2);
                    self.extents.truncate(saved.2);
                    if let (Some(t), Some((fields, trail))) = (&mut self.trace, traced) {
                        t.fields.truncate(fields);
                        t.trail.truncate(trail);
                        t.failed = None;
                        t.broken.take();
                    }
                    last = Some(e);
                }
            }
        }
        let e = last.expect("an either has alternatives");
        Err(invalid(format!(
            "no alternative decodes; the last failed with: {}",
            e.reason()
        ))
        .at(r.byte_pos()))
    }

    /// Read a reference: its object is recorded, to be read later.
    fn decode_ref(
        &mut self,
        node: &RefNode,
        r: &mut Reader,
        frame: &Frame,
        index: Option<u64>,
        order: Order,
    ) -> Result<Value, Error> {
        let at = r.byte_pos();
        let stored = self.decode_node(&Node::Int(node.storage), r, frame, index, order)?;
        let stored = stored.as_int().expect("reference storage fits i128");
        if node.null == Some(stored) {
            return Ok(Value::None);
        }
        let base = match &node.base {
            Some(b) => self
                .eval(b, frame, index)?
                .as_int()
                .ok_or_else(|| invalid("the base is not an integer"))?,
            None => 0,
        };
        let unit = match &node.unit {
            Some(u) => self.eval_u64(u, frame, index, "the unit")? as i128,
            None => 1,
        };
        let address = stored
            .checked_mul(unit)
            .and_then(|x| x.checked_add(base))
            .ok_or_else(|| invalid("the address overflows").at(at))?;
        let address = u64::try_from(address)
            .map_err(|_| invalid(format!("the address {address} is negative")).at(at))?;
        let space = match node.space {
            None => Where::Space(self.space),
            Some(s) => Where::Cell(frame.space_cell(s)),
        };
        if self.objects.len() as u64 >= self.limits.max_collection_size {
            return Err(err(ErrorKind::Limit {
                limit: "max_collection_size",
                max: self.limits.max_collection_size,
                actual: self.objects.len() as u64 + 1,
            }));
        }
        let args = self.eval_args(&node.args, frame, index)?;
        self.objects.push(Slot::Pending(Pending {
            target: node.target,
            args,
            space,
            address,
            order: order.0,
            bit_order: r.bit_order,
        }));
        Ok(Value::Ref(ObjectId(self.objects.len() - 1)))
    }

    /// The canonical id of an object: references to one object share it.
    pub fn canonical(&self, mut id: usize) -> usize {
        while let Some(Slot::Alias(next)) = self.objects.get(id) {
            id = *next;
        }
        id
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    /// Read the object `id` if it has not been read yet.
    pub fn resolve(&mut self, id: usize) -> Result<usize, Error> {
        let id = self.canonical(id);
        match self.objects.get(id) {
            Some(Slot::Pending(_)) => {}
            Some(Slot::Reading) => {
                return Err(invalid(
                    "the references form a cycle: an object is reached again while it is being read",
                ));
            }
            Some(Slot::Failed(e)) => return Err(e.clone()),
            _ => return Ok(id),
        }
        let Slot::Pending(p) = std::mem::replace(&mut self.objects[id], Slot::Reading) else {
            unreachable!()
        };
        let result = self.read_object(id, p);
        if let Err(e) = &result {
            self.objects[id] = Slot::Failed(e.clone());
        }
        result
    }

    fn read_object(&mut self, id: usize, p: Pending) -> Result<usize, Error> {
        let space = match &p.space {
            Where::Space(s) => *s,
            Where::Cell(cell) => cell.get().ok_or_else(|| {
                invalid("a reference points into an address space that is absent")
            })?,
        };
        let key = (space, p.target, p.address);
        if let Some(entries) = self.memo.get(&key)
            && let Some((_, canonical)) = entries.iter().find(|(a, _)| {
                a.len() == p.args.values.len()
                    && a.iter()
                        .zip(&p.args.values)
                        .all(|(x, y)| values_equal(x, y))
            })
        {
            let canonical = *canonical;
            self.objects[id] = Slot::Alias(canonical);
            // The object it is the same as may itself be unread or being read.
            return self.resolve(canonical);
        }
        self.memo
            .entry(key)
            .or_default()
            .push((p.args.values.clone(), id));
        let len = self.spaces[space].len() as u64;
        let type_name = self.prog.types[p.target].name.clone();
        if p.address > len {
            return Err(invalid(format!(
                "a reference to `{type_name}` points to {}, past the end of its {len}-byte space",
                p.address
            ))
            .at(p.address));
        }
        let outer = (
            std::mem::replace(&mut self.input, self.spaces[space].clone()),
            self.space,
            self.depth,
        );
        let outer_path = (
            std::mem::replace(&mut self.owner, Owner::Object(id)),
            std::mem::take(&mut self.path),
        );
        let outer_trail = self.trace.as_mut().map(|t| {
            let name = format!("<{type_name} at {}>", p.address);
            std::mem::replace(&mut t.trail, vec![name.into()])
        });
        self.space = space;
        self.depth = 0;
        let mut reader = Reader::at(p.address, len, p.bit_order);
        let result = self.decode_type(p.target, p.args, &mut reader, Order(p.order));
        self.input = outer.0;
        self.space = outer.1;
        self.depth = outer.2;
        (self.owner, self.path) = outer_path;
        if let (Some(t), Some(trail)) = (&mut self.trace, outer_trail) {
            t.trail = trail;
        }
        let value = result.map_err(|e| e.within(&format!("<{type_name} at {}>", p.address)))?;
        let end = reader.byte_pos();
        self.extents[space] = self.extents[space].max(end);
        self.objects[id] = Slot::Done(Object {
            value,
            type_name,
            space,
            address: p.address,
            size: end - p.address,
        });
        Ok(id)
    }

    /// Read every object, including those found while reading others.
    pub fn resolve_all(&mut self) -> Result<(), Error> {
        let mut i = 0;
        while i < self.objects.len() {
            self.resolve(i)?;
            i += 1;
        }
        Ok(())
    }

    /// Every object read so far, by canonical id.
    pub fn objects(&self) -> impl Iterator<Item = (usize, &Object)> {
        self.objects
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Slot::Done(o) => Some((i, o)),
                _ => None,
            })
    }

    pub fn set_object_value(&mut self, id: usize, value: Value) {
        if let Slot::Done(o) = &mut self.objects[id] {
            o.value = value;
        }
    }

    pub fn object(&self, id: usize) -> Option<&Object> {
        match &self.objects[self.canonical(id)] {
            Slot::Done(o) => Some(o),
            _ => None,
        }
    }

    /// The value with every reference replaced by its object, read on
    /// demand. Shared objects are copied; a cycle is an error.
    ///
    /// Objects are moved out of the decoder, not copied: afterwards it
    /// no longer holds their values, so this is for a decode that keeps
    /// only the expanded value.
    pub fn take_expanded(&mut self, mut value: Value) -> Result<Value, Error> {
        // Without objects the value holds no references: nothing to do.
        if self.objects.is_empty() {
            return Ok(value);
        }
        let mut budget = self.limits.max_collection_size;
        let mut expanded = HashMap::new();
        self.expand_in_place(&mut value, &mut Vec::new(), &mut budget, &mut expanded)?;
        Ok(value)
    }

    /// Replace the references in `value`, returning how many levels of
    /// them were replaced one inside another. `expanded` holds each
    /// finished object with its own count.
    fn expand_in_place(
        &mut self,
        value: &mut Value,
        stack: &mut Vec<usize>,
        budget: &mut u64,
        expanded: &mut HashMap<usize, (Value, usize)>,
    ) -> Result<usize, Error> {
        let mut levels = 0;
        match value {
            Value::Ref(ObjectId(id)) => {
                let id = self.resolve(*id)?;
                if stack.contains(&id) {
                    let o = self.object(id).expect("resolved");
                    return Err(invalid(format!(
                        "the references form a cycle through `{}` at {}; decode a document to keep cyclic references",
                        o.type_name, o.address
                    )));
                }
                // Copying shared objects can grow exponentially in a
                // hostile input: bound the copies.
                if *budget == 0 {
                    return Err(err(ErrorKind::Limit {
                        limit: "max_collection_size",
                        max: self.limits.max_collection_size,
                        actual: self.limits.max_collection_size + 1,
                    }));
                }
                *budget -= 1;
                // A shared object is expanded once; later references copy
                // the result.
                if let Some((done, levels)) = expanded.get(&id) {
                    self.check_expansion(stack.len() + levels)?;
                    *value = done.clone();
                    return Ok(*levels);
                }
                self.check_expansion(stack.len() + 1)?;
                let Slot::Done(object) = &mut self.objects[id] else {
                    unreachable!("resolved")
                };
                let mut inner = std::mem::replace(&mut object.value, Value::None);
                stack.push(id);
                let result = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
                    self.expand_in_place(&mut inner, stack, budget, expanded)
                });
                stack.pop();
                levels = result? + 1;
                // The clone shares its fields, so the object around this
                // one copies it in constant time.
                *value = inner.clone();
                expanded.insert(id, (value.clone(), levels));
            }
            Value::Array(items) => {
                // Only elements that can hold references are visited, so
                // an array of scalars is neither copied nor walked.
                if items.iter().any(may_hold_refs) {
                    for item in Arc::make_mut(items).iter_mut() {
                        levels = levels.max(self.expand_in_place(item, stack, budget, expanded)?);
                    }
                }
            }
            Value::Struct(s) => {
                for item in s.values_mut() {
                    let inner = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
                        self.expand_in_place(item, stack, budget, expanded)
                    })?;
                    levels = levels.max(inner);
                }
            }
            _ => {}
        }
        Ok(levels)
    }

    /// Objects nested by expanding references count as nesting, as
    /// structs inside structs do.
    fn check_expansion(&self, levels: usize) -> Result<(), Error> {
        if levels as u64 > self.limits.max_nesting_depth as u64 {
            return Err(err(ErrorKind::Limit {
                limit: "max_nesting_depth",
                max: self.limits.max_nesting_depth as u64,
                actual: levels as u64,
            }));
        }
        Ok(())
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

    fn decode_framed(
        &mut self,
        inner: &Node,
        f: &CFrame,
        r: &mut Reader,
        frame: &Frame,
        index: Option<u64>,
        order: Order,
    ) -> Result<Value, Error> {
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
                            invalid(format!(
                                "no terminator {} before the region ends",
                                Value::bytes(terminator.clone())
                            ))
                            .at(start as u64)
                        });
                    }
                }
            }
        };
        // A bytes or text value is bounded by max_field_length as soon as
        // its size is known, before any of it is read.
        if matches!(inner, Node::Bytes | Node::Str(_)) && size > self.limits.max_field_length {
            return Err(err(ErrorKind::Limit {
                limit: "max_field_length",
                max: self.limits.max_field_length,
                actual: size,
            })
            .at(r.byte_pos()));
        }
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
                err(ErrorKind::UnexpectedEnd {
                    needed: size,
                    available,
                })
                .at(region_start)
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
                    Node::Str(enc) => Value::str(
                        scalar::decode_text(&raw, *enc).map_err(|m| invalid(m).at(region_start))?,
                    ),
                    _ => Value::bytes(raw),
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

    /// An exact-count array of whole-byte integers or floats, read in
    /// one pass: the same values and errors as element by element,
    /// without per-element dispatch. `None` for any other element.
    fn scalar_array(
        &mut self,
        element: &Node,
        n: u64,
        r: &mut Reader,
        order: Order,
    ) -> Result<Option<Vec<Value>>, Error> {
        let (bytes, convert): (u32, ScalarConvert) = match element {
            Node::Int(t) if t.bits % 8 == 0 && t.bits <= 64 => {
                let signed = t.signed;
                (t.bits / 8, &move |b: &[u8], o| {
                    scalar::int_from_bytes(b, o, signed)
                })
            }
            Node::Float { format, .. } => {
                let format = *format;
                (format.bits() / 8, &move |b: &[u8], o| {
                    Value::Float(scalar::float_from_bytes(b, format, o))
                })
            }
            _ => return Ok(None),
        };
        let explicit = match element {
            Node::Int(t) => t.byte_order,
            Node::Float { byte_order, .. } => *byte_order,
            _ => None,
        };
        let o = if bytes == 1 {
            ByteOrder::Big
        } else {
            order.get(explicit)?
        };
        r.align();
        let width = bytes as u64;
        let available = r.remaining();
        // A short input fails at the first element that does not fit,
        // as the element-by-element read does.
        let whole = n.min(available / width);
        let start = r.take(whole * width)?.start;
        let input = &self.input[start..start + (whole * width) as usize];
        let items: Vec<Value> = input
            .chunks_exact(bytes as usize)
            .map(|b| convert(b, o))
            .collect();
        if whole < n {
            return Err(r.short(width).within(&format!("[{whole}]")));
        }
        Ok(Some(items))
    }

    fn decode_element(
        &mut self,
        element: &Node,
        r: &mut Reader,
        frame: &Frame,
        i: u64,
        order: Order,
    ) -> Result<Value, Error> {
        self.path.push(Seg::Index(i));
        if let Some(t) = &mut self.trace {
            t.trail.push(format!("[{i}]").into());
        }
        let v = self.decode_node(element, r, frame, Some(i), order);
        if let Some(t) = &mut self.trace {
            t.trail.pop();
        }
        self.path.pop();
        v
    }

    fn decode_array(
        &mut self,
        element: &Node,
        count: &CCount,
        r: &mut Reader,
        frame: &Frame,
        order: Order,
    ) -> Result<Value, Error> {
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
            if let Some(items) = self.scalar_array(element, n, r, order)? {
                return Ok(Value::Array(items.into()));
            }
            // Never allocate for more elements than the input can hold.
            items.reserve(n.min(r.remaining() + 1) as usize);
            for i in 0..n {
                let v = self
                    .decode_element(element, r, frame, i, order)
                    .map_err(|e| e.within(&format!("[{i}]")));
                let v = v?;
                items.push(v);
            }
            return Ok(Value::Array(items.into()));
        }
        // In a greedy array of bit fields, bits too few for an element at
        // the end of the last byte are padding.
        let element_bits = match count {
            CCount::Rest => self.prog.fixed_bits(element).filter(|b| b % 8 != 0),
            _ => None,
        };
        let mut i = 0u64;
        loop {
            if let CCount::Rest = count {
                let left = (r.end * 8).saturating_sub(r.pos);
                if left == 0 || element_bits.is_some_and(|b| left < b && left < 8) {
                    break;
                }
            }
            check_count(i + 1)?;
            let before = r.pos;
            let v = self
                .decode_element(element, r, frame, i, order)
                .map_err(|e| e.within(&format!("[{i}]")));
            let v = v?;
            if r.pos == before && !matches!(count, CCount::Until(_)) {
                return Err(
                    invalid("an array element read no data, so the array would never end")
                        .within(&format!("[{i}]")),
                );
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
                        return Err(invalid(
                            "an array element read no data, so the array would never end",
                        )
                        .within(&format!("[{i}]")));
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
        Ok(Value::Array(items.into()))
    }
}

pub(crate) fn byte_order_value(v: &Value) -> Result<ByteOrder, Error> {
    match v.as_str() {
        Some("little") => Ok(ByteOrder::Little),
        Some("big") => Ok(ByteOrder::Big),
        _ => Err(invalid(format!(
            "a byte order is `little` or `big`, not {v}"
        ))),
    }
}

/// The bytes a space was stored as: its region of the enclosing space.
fn raw_stored(input: &Bytes, start: u64, end: u64) -> Bytes {
    input.slice(start as usize..end as usize)
}
