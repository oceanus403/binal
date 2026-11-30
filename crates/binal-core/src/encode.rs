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
//! Every computed value given in a plain value must equal the computed
//! one: the encoder checks it, it never overrides it silently. In a
//! document, computed values are what was read, so they are recomputed.
//!
//! Each address space is written by its own level: a `space` value is
//! encoded into a fresh writer, which is finished -- allocations placed,
//! patches applied, deferred values verified -- before its bytes, after
//! the space's codec, are written into the enclosing space.
//!
//! A reference's object is **allocated**: appended to its space when the
//! space is finished, or into the named space when that is written.
//! Equal objects of one type in one space are stored once. An object
//! from a decoded [`crate::Document`] is first tried at the address it
//! was read from, and moved to the end only if that would overlap data
//! already written -- so an edited document keeps its layout wherever
//! it can, and relocates what no longer fits.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use bytes::Bytes;

use crate::compile::{
    Body, CArg, CCount, CExpr, CFrame, CPiece, FieldPlan, GatherNode, MemberPlan, Node, Program,
    RefNode, SpaceRef, StructPlan, TypeId,
};
use crate::decode::{Owner, STACK_GROWTH, STACK_RED_ZONE, Seg, SpaceKey, byte_order_value};
use crate::error::{Error, ErrorKind, Limits, Phase};
use crate::eval::{
    EvalError, EvalResult, Facts, Host, HostScope, eval, to_u64, truth, values_equal,
};
use crate::io::Writer;
use crate::scalar;
use crate::schema::{BitOrder, ByteOrder, IntType};
use crate::value::{ObjectId, StructValue, Value};

fn err(kind: ErrorKind) -> Error {
    Error::new(Phase::Encode, kind)
}

/// The value is not of the shape the schema needs.
fn wrong(message: impl Into<String>) -> Error {
    err(ErrorKind::WrongValue(message.into()))
}

/// The value has the right shape but breaks a rule the layout imposes:
/// it does not fit its width, or disagrees with a count or a size.
fn constraint(message: impl Into<String>) -> Error {
    err(ErrorKind::Constraint(message.into()))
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
    param_names: Arc<[Arc<str>]>,
    values: Vec<Value>,
    /// Whether `values[slot]` is final. A computed field is unknown
    /// until it is computed.
    known: Vec<bool>,
    /// Whether the input gave the field at all: a field given as none
    /// (a null reference, an absent conditional field) is given.
    given: Vec<bool>,
    spans: Vec<Option<(u64, u64)>>,
    params: Vec<Value>,
    space_params: Vec<Option<SpaceCell>>,
    space_cells: Vec<(usize, SpaceCell)>,
    start: u64,
    /// The level (address space) the struct is written in.
    level: usize,
    /// The struct's place in the document being encoded, if one is.
    place: Option<SpaceKey>,
    /// The cursor's byte position before the member being written.
    cursor: u64,
    /// For each gathered space: its stored bytes, and how many of them
    /// the pieces written so far took.
    gathers: Vec<(usize, Vec<u8>, usize)>,
    /// `None` for the frame of a type alias, which has no fields.
    plan: Option<&'p StructPlan>,
}

/// An address space's state while encoding, shared by the references
/// that point into it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SpaceState {
    NotYet,
    Open(usize),
    Closed,
}

type SpaceCell = Rc<RefCell<SpaceState>>;

#[derive(Default)]
struct EArgs {
    values: Vec<Value>,
    spaces: Vec<Option<SpaceCell>>,
}

/// Where an object is allocated.
enum Dest {
    /// The space of the level with this id.
    Level(usize),
    /// A named space, when it is written.
    Cell(SpaceCell),
}

struct EObject {
    target: TypeId,
    args: EArgs,
    value: Value,
    dest: Dest,
    order: Option<ByteOrder>,
    bit_order: BitOrder,
    align: u64,
    intern: bool,
    /// Its address must be `base + n * unit` for the reference that
    /// allocated it.
    base: i128,
    unit: i128,
    /// Where a decoded document read it and how large it was, to keep it
    /// there if it still fits.
    preferred: Option<(u64, u64)>,
    /// The document space it was read from.
    doc_space: Option<usize>,
    address: Option<u64>,
    document_id: Option<usize>,
}

/// A reference's reserved storage, filled once its object is placed.
struct PointerPatch {
    start_bit: u64,
    storage: IntType,
    order: Option<ByteOrder>,
    bit_order: BitOrder,
    base: i128,
    unit: i128,
    object: usize,
    applied: bool,
}

/// One address space being written.
struct Level<'p> {
    id: usize,
    w: Writer,
    patches: Vec<Patch<'p>>,
    placements: Vec<Placement<'p>>,
    deferred: Vec<Deferred<'p>>,
    pointers: Vec<PointerPatch>,
    /// Set once every byte is written: input-dependent expressions such
    /// as `rfind` then read the output, as a decoder would read it.
    finished: bool,
    /// The named space this level writes, if any.
    cell: Option<SpaceCell>,
    /// The document space this level re-writes, if it is one.
    doc_space: Option<usize>,
    /// Where this space's first bit lands in the output, when its bytes
    /// are stored as they are (no codec, or reversed): for layouts.
    origin: Option<u64>,
}

impl Level<'_> {
    fn new(id: usize, w: Writer, cell: Option<SpaceCell>) -> Self {
        Level {
            id,
            w,
            patches: Vec::new(),
            placements: Vec::new(),
            deferred: Vec::new(),
            pointers: Vec::new(),
            finished: false,
            cell,
            doc_space: None,
            origin: None,
        }
    }
}

/// Where an object was read: (space, address, size).
pub(crate) type ReadAt = (usize, u64, u64);

/// What a decoded document contributes to its re-encoding.
pub(crate) struct DocumentObjects {
    /// By object id: the value, and where it was read.
    pub objects: Vec<Option<(Value, ReadAt)>>,
    /// Spaces by identity, with their contents and stored bytes.
    pub spaces: std::collections::HashMap<SpaceKey, usize>,
    /// Where positioned fields were read, by value path.
    pub positions: std::collections::HashMap<SpaceKey, (u64, u64)>,
    pub contents: Vec<(Bytes, Bytes)>,
    /// How far into each space its values and objects were read.
    pub extents: Vec<u64>,
    /// Varints stored in a longer form than needed, by value path.
    pub long_varints: std::collections::HashMap<SpaceKey, Vec<(Value, Bytes)>>,
    /// By object id: the id of the object it is another reference to.
    pub canonical: Vec<usize>,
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
    /// The value path of the struct the field belongs to.
    owner: Owner,
    vpath: Vec<Seg>,
}

/// A size, count, or position verified after patching.
struct Deferred<'p> {
    frame: FrameRef<'p>,
    expr: &'p CExpr,
    actual: Value,
    what: &'static str,
    path: String,
    /// For an `until` condition: the element it judges, its frame, and
    /// its index.
    element: Option<(Value, FrameRef<'p>, u64)>,
    /// The frame's cursor when the value was deferred: what `here()`
    /// reads when it is verified.
    cursor: u64,
}

pub(crate) struct Encoder<'p> {
    prog: &'p Program,
    limits: Limits,
    host: Option<Arc<dyn Host>>,
    /// The space being written, and the spaces enclosing it.
    cur: Level<'p>,
    outer: Vec<Level<'p>>,
    next_level: usize,
    depth: u32,
    /// The path of the field being encoded, for deferred errors.
    path: Vec<Arc<str>>,
    /// When recording a layout: every field written, as (path, start
    /// bit, end bit).
    pub layout: Option<Vec<(String, u64, u64)>>,
    objects: Vec<EObject>,
    document: Option<Rc<DocumentObjects>>,
    /// Document object id to allocated object.
    document_map: std::collections::HashMap<usize, usize>,
    /// The handle of the `space` field being written, for its node.
    field_space: Option<SpaceCell>,
    /// Nesting of `measure` calls, to bound sizes that depend on each other.
    measuring: std::cell::Cell<u32>,
    /// Where in the value being written the encoder is.
    owner: Owner,
    vpath: Vec<Seg>,
    /// The frame of the struct written last.
    last_frame: Option<FrameRef<'p>>,
}

struct Scope<'a, 'p> {
    frame: &'a EFrame<'p>,
    /// The frame itself, to measure fields by encoding them.
    frame_ref: Option<&'a FrameRef<'p>>,
    enc: &'a Encoder<'p>,
    index: Option<u64>,
}

impl<'a, 'p> Scope<'a, 'p> {
    /// The level the frame's struct is written in.
    fn level(&self) -> Option<&'a Level<'p>> {
        self.enc.level(self.frame.level)
    }
}

impl Facts for Scope<'_, '_> {
    fn host(&self) -> Option<(&dyn Host, HostScope)> {
        let host = self.enc.host.as_deref()?;
        let mut values = Vec::new();
        if let Some(plan) = self.frame.plan {
            for (slot, name) in plan.names.iter().enumerate() {
                if self.frame.known[slot] && !plan.fields[slot].anonymous {
                    values.push((name.clone(), self.frame.values[slot].clone()));
                }
            }
        }
        for (name, value) in self.frame.param_names.iter().zip(&self.frame.params) {
            values.push((name.clone(), value.clone()));
        }
        Some((host, HostScope { values, it: None }))
    }
    fn field(&self, slot: usize) -> EvalResult<&Value> {
        if self.frame.known[slot] {
            Ok(&self.frame.values[slot])
        } else {
            Err(EvalError::Unresolved)
        }
    }
    fn param(&self, index: usize) -> &Value {
        &self.frame.params[index]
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
    fn here(&self) -> u64 {
        self.frame.cursor
    }
    fn sizeof(&self, slot: usize) -> EvalResult<u64> {
        if let Some((_, data, _)) = self.frame.gathers.iter().find(|(s, ..)| *s == slot) {
            return Ok(data.len() as u64);
        }
        if let Some((s, e)) = self.frame.spans[slot] {
            return Ok(e.div_ceil(8) - s / 8);
        }
        // Not written yet: the size may still follow from the value, or
        // from encoding the value on its own.
        let field = &self.frame.plan().fields[slot];
        if self.frame.known[slot] && field.position.is_none() && field.align.is_none() {
            let value = &self.frame.values[slot];
            if let Some(bits) = self.enc.prog.value_bits(&field.node, value) {
                return Ok(bits.div_ceil(8));
            }
            if let Some(frame) = self.frame_ref
                && let Some(bytes) = self.enc.measure(&field.node, slot, value, frame)
            {
                return Ok(bytes);
            }
        }
        Err(EvalError::Unresolved)
    }
    fn offsetof(&self, slot: usize) -> EvalResult<u64> {
        self.frame.spans[slot]
            .map(|(s, _)| s / 8)
            .ok_or(EvalError::Unresolved)
    }
    fn bytesof(&self, slot: usize) -> EvalResult<Bytes> {
        let (s, e) = self.frame.spans[slot].ok_or(EvalError::Unresolved)?;
        let level = self.level().ok_or(EvalError::Unresolved)?;
        // Bytes still waiting for a patch are not final.
        if level
            .patches
            .iter()
            .any(|p| !p.applied && p.start_bit < e && s < p.start_bit + p.bits)
            || level
                .pointers
                .iter()
                .any(|p| !p.applied && p.start_bit < e && s < p.start_bit + p.storage.bits as u64)
        {
            return Err(EvalError::Unresolved);
        }
        Ok(Bytes::copy_from_slice(
            &level.w.buf[(s / 8) as usize..e.div_ceil(8) as usize],
        ))
    }
    fn input(&self) -> Option<&[u8]> {
        self.level().filter(|l| l.finished).map(|l| &l.w.buf[..])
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

/// The bit pattern of an integer value of type `t`, or why it has none.
fn int_raw(t: IntType, value: &Value) -> Result<u128, Error> {
    scalar::int_to_raw(value, t.bits, t.signed).ok_or_else(|| {
        constraint(format!(
            "{value} does not fit a{} {}-bit integer",
            if t.signed { " signed" } else { "n unsigned" },
            t.bits
        ))
    })
}

impl<'p> Encoder<'p> {
    pub fn new(prog: &'p Program, limits: Limits) -> Self {
        Self::with_writer(prog, limits, Writer::new(limits.max_input_size))
    }

    pub fn with_writer(prog: &'p Program, limits: Limits, w: Writer) -> Self {
        Encoder {
            prog,
            limits,
            cur: Level {
                origin: Some(0),
                ..Level::new(0, w, None)
            },
            outer: Vec::new(),
            next_level: 1,
            depth: 0,
            path: Vec::new(),
            objects: Vec::new(),
            document: None,
            document_map: std::collections::HashMap::new(),
            field_space: None,
            host: None,
            layout: None,
            measuring: std::cell::Cell::new(0),
            owner: Owner::Root,
            vpath: Vec::new(),
            last_frame: None,
        }
    }

    /// The encoded size in bytes of `value` as `node`, by encoding it on
    /// its own; `None` if that needs something not known yet. Sizes do
    /// not depend on byte order or on reserved values, so neither
    /// matters here.
    fn measure(
        &self,
        node: &'p Node,
        slot: usize,
        value: &Value,
        frame: &FrameRef<'p>,
    ) -> Option<u64> {
        // A space's contents include objects allocated into it later.
        if self.measuring.get() >= 8 || contains_space(node) {
            return None;
        }
        self.measuring.set(self.measuring.get() + 1);
        let mut scratch = self.scratch();
        if let Some((owner, vpath)) = frame.borrow().place.clone() {
            scratch.document = self.document.clone();
            scratch.owner = owner;
            scratch.vpath = vpath;
            scratch.vpath.push(Seg::Field(slot as u32));
        }
        scratch.measuring.set(self.measuring.get());
        scratch.cur.w.bit_order = self.cur.w.bit_order;
        let result = scratch.encode_node(node, value, frame, None, Order(Some(ByteOrder::Big)));
        self.measuring.set(self.measuring.get() - 1);
        result.ok()?;
        Some(scratch.cur.w.pos.div_ceil(8))
    }

    /// Re-encode a document: the root space is written over the
    /// original input, so bytes the schema does not describe are kept.
    pub fn with_host(mut self, host: Option<Arc<dyn Host>>) -> Self {
        self.host = host;
        self
    }

    pub fn with_document(mut self, document: DocumentObjects) -> Self {
        let base = document.contents[0].0.to_vec();
        self.cur.w = Writer::over(base, self.limits.max_input_size);
        self.cur.doc_space = Some(0);
        self.document = Some(Rc::new(document));
        self
    }

    pub fn encode_root(
        &mut self,
        id: TypeId,
        args: Vec<Value>,
        value: &Value,
    ) -> Result<(), Error> {
        self.encode_type(
            id,
            EArgs {
                values: args,
                spaces: Vec::new(),
            },
            value,
            Order(None),
        )?;
        self.finish_level()
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.cur.w.into_bytes()
    }

    /// The open level `id`; none in a scratch encoder, for a frame of
    /// the encoder it belongs to.
    fn level(&self, id: usize) -> Option<&Level<'p>> {
        if self.cur.id == id {
            return Some(&self.cur);
        }
        self.outer.iter().find(|l| l.id == id)
    }

    /// Place everything allocated into the current space, fill in every
    /// reserved value, and verify what was deferred.
    fn finish_level(&mut self) -> Result<(), Error> {
        loop {
            let placed = self.place_allocated()?;
            let objects = self.place_objects()?;
            if !placed && !objects {
                break;
            }
        }
        self.apply_patches()?;
        self.cur.finished = true;
        self.verify_deferred()
    }

    fn eval_args(
        &self,
        args: &[CArg],
        frame: &FrameRef<'p>,
        index: Option<u64>,
    ) -> Result<EArgs, Error> {
        let mut out = EArgs::default();
        for a in args {
            match a {
                CArg::Value(e) => {
                    out.values.push(self.eval_now(e, frame, index)?);
                    out.spaces.push(None);
                }
                CArg::Space(r) => {
                    out.values.push(Value::None);
                    out.spaces.push(Some(space_cell(&frame.borrow(), *r)));
                }
            }
        }
        Ok(out)
    }

    fn eval(&self, e: &CExpr, frame: &FrameRef<'p>, index: Option<u64>) -> EvalResult<Value> {
        let f = frame.borrow();
        eval(
            e,
            &Scope {
                frame: &f,
                frame_ref: Some(frame),
                enc: self,
                index,
            },
        )
    }

    fn eval_now(
        &self,
        e: &CExpr,
        frame: &FrameRef<'p>,
        index: Option<u64>,
    ) -> Result<Value, Error> {
        self.eval(e, frame, index).map_err(from_eval)
    }

    fn encode_type(
        &mut self,
        id: TypeId,
        args: EArgs,
        value: &Value,
        order: Order,
    ) -> Result<(), Error> {
        if self.depth >= self.limits.max_nesting_depth {
            return Err(err(ErrorKind::Limit {
                limit: "max_nesting_depth",
                max: self.limits.max_nesting_depth as u64,
                actual: self.depth as u64 + 1,
            }));
        }
        self.depth += 1;
        let prog = self.prog;
        let result = stacker::maybe_grow(STACK_RED_ZONE, STACK_GROWTH, || {
            match &prog.types[id].body {
                Body::Struct(plan) => self.encode_struct(id, plan, args, value, order),
                Body::Alias(node) => {
                    let frame = Rc::new(RefCell::new(EFrame {
                        param_names: prog.types[id].param_names.clone(),
                        values: Vec::new(),
                        known: Vec::new(),
                        given: Vec::new(),
                        spans: Vec::new(),
                        params: args.values,
                        space_params: args.spaces,
                        space_cells: Vec::new(),
                        start: self.cur.w.byte_pos(),
                        level: self.cur.id,
                        place: None,
                        cursor: self.cur.w.byte_pos(),
                        gathers: Vec::new(),
                        plan: None,
                    }));
                    self.encode_node(node, value, &frame, None, order)
                }
                Body::Enum(_) => unreachable!("enums are encoded as Node::Enum"),
            }
        });
        self.depth -= 1;
        result
    }

    /// The enum value `name` names in enum `id`, or the name itself
    /// when it names no variant (encoding the field reports that).
    fn variant_named(&self, id: TypeId, name: &str) -> Value {
        let Body::Enum(plan) = &self.prog.types[id].body else {
            unreachable!("Node::Enum names an enum")
        };
        match plan.variants.iter().find(|(n, _)| &**n == name) {
            Some((_, raw)) => Value::Enum(Box::new(plan.value(*raw).expect("a variant"))),
            None => Value::Str(name.into()),
        }
    }

    fn encode_struct(
        &mut self,
        id: TypeId,
        plan: &'p StructPlan,
        args: EArgs,
        value: &Value,
        inherited: Order,
    ) -> Result<(), Error> {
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
        let mut present = Vec::with_capacity(n);
        for f in &plan.fields {
            let v = if f.anonymous {
                None
            } else {
                given.get(&f.name)
            };
            values.push(match (v, &f.node) {
                // An enum given by a variant's name is that variant:
                // expressions see the value a decoder would produce.
                (Some(Value::Str(name)), Node::Enum { id }) => self.variant_named(*id, name),
                _ => v.cloned().unwrap_or(Value::None),
            });
            // A computed field is known once computed; a given value
            // for it is only checked against the computed one.
            known.push(f.value.is_none() && v.is_some());
            present.push(v.is_some());
        }
        let frame = Rc::new(RefCell::new(EFrame {
            param_names: self.prog.types[id].param_names.clone(),
            values,
            known,
            given: present,
            spans: vec![None; n],
            params: args.values,
            space_params: args.spaces,
            space_cells: plan
                .space_slots
                .iter()
                .map(|&s| (s, Rc::new(RefCell::new(SpaceState::NotYet))))
                .collect(),
            start: self.cur.w.byte_pos(),
            level: self.cur.id,
            place: self
                .document
                .is_some()
                .then(|| (self.owner, self.vpath.clone())),
            cursor: self.cur.w.byte_pos(),
            gathers: Vec::new(),
            plan: Some(plan),
        }));
        // A gathered space is encoded first: its bytes are what its
        // pieces, which come before it, will hold.
        for (slot, f) in plan.fields.iter().enumerate() {
            if let Node::Gather(g) = &f.node {
                let value = frame.borrow().values[slot].clone();
                if value.is_none() {
                    continue;
                }
                self.vpath.push(Seg::Field(slot as u32));
                let data = self.gather_bytes(g, &value, &frame, inherited);
                self.vpath.pop();
                let data = data.map_err(|e| e.within(&f.name))?;
                frame.borrow_mut().gathers.push((slot, data, 0));
            }
        }
        let entry_bit_order = self.cur.w.bit_order;
        let mut order = inherited;
        for member in &plan.members {
            frame.borrow_mut().cursor = self.cur.w.byte_pos();
            match member {
                MemberPlan::ByteOrder(e) => {
                    order = Order(Some(byte_order_value(&self.eval_now(e, &frame, None)?)?))
                }
                MemberPlan::BitOrder(o) => self.cur.w.set_bit_order(*o),
                MemberPlan::Seek(e) => match self.eval(e, &frame, None) {
                    Ok(v) => {
                        let at = to_u64(&v, "the seek position").map_err(from_eval)?;
                        self.cur.w.align();
                        self.cur.w.pos = at * 8;
                    }
                    // Not known yet: the data goes where the cursor is.
                    Err(EvalError::Unresolved) => {}
                    Err(e) => return Err(from_eval(e)),
                },
                MemberPlan::Let(slot, e) => {
                    let v = self
                        .eval_now(e, &frame, None)
                        .map_err(|e| e.within(&plan.fields[*slot].name))?;
                    let mut f = frame.borrow_mut();
                    f.values[*slot] = v;
                    f.known[*slot] = true;
                }
                MemberPlan::Field(slot) => {
                    let field = &plan.fields[*slot];
                    self.path.push(field.name.clone());
                    let result = self.encode_field(field, *slot, &frame, order);
                    self.path.pop();
                    result.map_err(|e| e.within(&field.name))?;
                }
            }
        }
        self.cur.w.set_bit_order(entry_bit_order);
        // Checks that can be decided now are; the rest wait for patches.
        for (slot, field) in plan.fields.iter().enumerate() {
            for (check, text) in &field.checks {
                if frame.borrow().spans[slot].is_none() {
                    continue;
                }
                match self.eval(check, &frame, None) {
                    Ok(v) => {
                        if !truth(&v).map_err(from_eval)? {
                            return Err(
                                err(ErrorKind::CheckFailed(text.clone())).within(&field.name)
                            );
                        }
                    }
                    Err(EvalError::Unresolved) => self.cur.deferred.push(Deferred {
                        frame: frame.clone(),
                        expr: check,
                        actual: Value::Bool(true),
                        what: "check",
                        path: self.path_with(&field.name),
                        element: None,
                        cursor: frame.borrow().cursor,
                    }),
                    Err(e) => return Err(from_eval(e).within(&field.name)),
                }
            }
        }
        self.last_frame = Some(frame);
        Ok(())
    }

    fn path_with(&self, last: &str) -> String {
        let mut p: Vec<&str> = self.path.iter().map(|s| &**s).collect();
        p.push(last);
        p.join(".")
    }

    fn encode_field(
        &mut self,
        field: &'p FieldPlan,
        slot: usize,
        frame: &FrameRef<'p>,
        order: Order,
    ) -> Result<(), Error> {
        self.vpath.push(Seg::Field(slot as u32));
        let result = self.encode_field_at(field, slot, frame, order);
        self.vpath.pop();
        result
    }

    fn encode_field_at(
        &mut self,
        field: &'p FieldPlan,
        slot: usize,
        frame: &FrameRef<'p>,
        order: Order,
    ) -> Result<(), Error> {
        let present = match &field.condition {
            Some(cond) => truth(&self.eval_now(cond, frame, None)?).map_err(from_eval)?,
            None => true,
        };
        let given = frame.borrow().values[slot].clone();
        if !present {
            if !given.is_none() {
                return Err(constraint(
                    "the field's condition is false, so it must be absent (none), but a value was given",
                ));
            }
            frame.borrow_mut().known[slot] = true;
            return Ok(());
        }
        if let Node::Gather(_) = &field.node {
            return self.finish_gather(slot, frame);
        }
        let piece_of = frame.borrow().plan.and_then(|p| p.piece_of[slot]);
        if let Some(gslot) = piece_of {
            self.fill_piece(gslot, slot, frame)?;
        }
        if field.value.is_none() && !frame.borrow().given[slot] && !is_pool(&field.node) {
            return Err(wrong("a value is required"));
        }
        if let Some(pos) = &field.position {
            match self.eval(pos, frame, None) {
                Ok(at) => {
                    let at = to_u64(&at, "the position").map_err(from_eval)?;
                    let (saved, saved_order) = (self.cur.w.pos, self.cur.w.bit_order);
                    self.cur.w.pos = at * 8;
                    let result = self.write_field(field, slot, frame, order);
                    self.cur.w.pos = saved;
                    self.cur.w.bit_order = saved_order;
                    return result;
                }
                Err(EvalError::Unresolved) => {
                    let vpath = self.vpath[..self.vpath.len().saturating_sub(1)].to_vec();
                    self.cur.placements.push(Placement {
                        frame: frame.clone(),
                        slot,
                        order: order.0,
                        bit_order: self.cur.w.bit_order,
                        owner: self.owner,
                        vpath,
                    });
                    return Ok(());
                }
                Err(e) => return Err(from_eval(e)),
            }
        }
        self.write_field(field, slot, frame, order)
    }

    /// Align, then write the field's value (or reserve it) at the cursor.
    fn write_field(
        &mut self,
        field: &'p FieldPlan,
        slot: usize,
        frame: &FrameRef<'p>,
        order: Order,
    ) -> Result<(), Error> {
        if let Some(align) = &field.align {
            let n =
                to_u64(&self.eval_now(align, frame, None)?, "the alignment").map_err(from_eval)?;
            if n == 0 {
                return Err(wrong("the alignment is zero"));
            }
            self.cur.w.align();
            let pad = (n - self.cur.w.byte_pos() % n) % n;
            self.cur.w.write_bytes(&vec![0; pad as usize])?;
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
                        self.cur.w.align();
                    }
                    let start = self.cur.w.pos;
                    self.cur.w.reserve(bits)?;
                    self.cur.patches.push(Patch {
                        frame: frame.clone(),
                        slot,
                        start_bit: start,
                        bits,
                        bit_order: self.cur.w.bit_order,
                        order: order.0,
                        applied: false,
                    });
                    frame.borrow_mut().spans[slot] = Some((start, self.cur.w.pos));
                    self.record(start);
                    return Ok(());
                }
                Err(e) => return Err(from_eval(e)),
            }
        }
        let value = frame.borrow().values[slot].clone();
        self.field_space = frame
            .borrow()
            .space_cells
            .iter()
            .find(|(s, _)| *s == slot)
            .map(|(_, c)| c.clone());
        let outer_first = self.cur.w.first.take();
        let result = self.encode_node(&field.node, &value, frame, None, order);
        let start = self.cur.w.first.unwrap_or(self.cur.w.pos);
        self.cur.w.first = outer_first.or(self.cur.w.first);
        result?;
        frame.borrow_mut().spans[slot] = Some((start, self.cur.w.pos));
        self.record(start);
        Ok(())
    }

    /// Record the field just written, when recording a layout. Fields in
    /// a space whose bytes are stored as they are have positions in the
    /// output; others (a compressed space) are not recorded.
    fn record(&mut self, start: u64) {
        let Some(origin) = self.cur.origin else {
            return;
        };
        if let Some(layout) = &mut self.layout {
            let mut path = String::new();
            for seg in &self.path {
                if !path.is_empty() && !seg.starts_with('[') {
                    path.push('.');
                }
                path.push_str(seg);
            }
            layout.push((path, origin + start, origin + self.cur.w.pos));
        }
    }

    fn set_computed(&self, frame: &FrameRef<'p>, slot: usize, v: Value) -> Result<(), Error> {
        let mut f = frame.borrow_mut();
        let given = &f.values[slot];
        // A document's computed values were read, not chosen: they are
        // recomputed. A plain value's are checked.
        if self.document.is_none() && !given.is_none() && !values_equal(given, &v) {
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
        self.cur.deferred.push(Deferred {
            frame: frame.clone(),
            expr,
            actual,
            what,
            path: self.path.iter().map(|s| &**s).collect::<Vec<_>>().join("."),
            element: None,
            cursor: frame.borrow().cursor,
        });
    }

    fn encode_node(
        &mut self,
        node: &'p Node,
        value: &Value,
        frame: &FrameRef<'p>,
        index: Option<u64>,
        order: Order,
    ) -> Result<(), Error> {
        match node {
            Node::Int(t) => self.write_int(*t, value, order),
            Node::Bits { width, signed } => {
                let w = to_u64(&self.eval_now(width, frame, index)?, "the bit width")
                    .map_err(from_eval)?;
                if !(1..=128).contains(&w) {
                    return Err(wrong(format!("the bit width {w} is not between 1 and 128")));
                }
                let raw = scalar::int_to_raw(value, w as u32, *signed)
                    .ok_or_else(|| constraint(format!("{value} does not fit {w} bits")))?;
                self.cur.w.write_bits(raw, w as u32)
            }
            Node::Float { format, byte_order } => {
                let v = match value {
                    Value::Float(v) => *v,
                    // An integer is accepted where it is exactly a float.
                    Value::Int(i) if i.unsigned_abs() <= 1 << 53 => *i as f64,
                    _ => return Err(wrong(format!("expected a float, found {}", value.kind()))),
                };
                let bytes =
                    scalar::float_to_bytes(v, *format, order.get(*byte_order)?).map_err(wrong)?;
                self.cur.w.write_bytes(&bytes)
            }
            Node::Bool => match value {
                Value::Bool(b) => self.cur.w.write_bytes(&[*b as u8]),
                _ => Err(wrong(format!("expected a boolean, found {}", value.kind()))),
            },
            Node::Flag => match value {
                Value::Bool(b) => self.cur.w.write_bits(*b as u128, 1),
                _ => Err(wrong(format!("expected a boolean, found {}", value.kind()))),
            },
            Node::VarInt(kind) => {
                let bytes = scalar::varint_encode(value, *kind).map_err(wrong)?;
                let stored = self.document.as_ref().and_then(|d| {
                    if d.long_varints.is_empty() {
                        return None;
                    }
                    d.long_varints
                        .get(&(self.owner, self.vpath.clone()))?
                        .iter()
                        .find(|(v, _)| values_equal(v, value))
                        .map(|(_, stored)| stored.clone())
                });
                self.cur.w.write_bytes(stored.as_deref().unwrap_or(&bytes))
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
            Node::Array { element, count } => {
                self.encode_array(element, count, value, frame, order)
            }
            Node::Type { id, args } => {
                let args = self.eval_args(args, frame, index)?;
                self.encode_type(*id, args, value, order)
            }
            Node::Space { codec, inner } => {
                let cell = self.field_space.take();
                self.encode_space(*codec, inner, value, frame, index, order, cell)
            }
            Node::Ref(node) => self.encode_ref(node, value, frame, index, order),
            Node::Gather(_) => {
                unreachable!("a gathered space is a field's whole type, written by its field")
            }
            Node::Either(arms) => {
                // The alternative the value says it is.
                let named = match value {
                    Value::Struct(s) => s.type_name(),
                    _ => None,
                };
                let arm = named.and_then(|name| {
                    arms.iter().find(|a| matches!(a, Node::Type { id, .. } if &*self.prog.types[*id].name == name))
                });
                match arm {
                    Some(arm) => self.encode_node(arm, value, frame, index, order),
                    None => Err(wrong(match named {
                        Some(name) => format!("`{name}` is not one of the alternatives"),
                        None => "a value of an `either` names its type (a struct value with a type name)".into(),
                    })),
                }
            }
            Node::Host { codec, storage } => {
                let stored = {
                    let f = frame.borrow();
                    let scope = Scope {
                        frame: &f,
                        frame_ref: Some(frame),
                        enc: self,
                        index,
                    };
                    let Some((host, hs)) = scope.host() else {
                        return Err(err(ErrorKind::Unsupported(
                            "the schema uses host conversions, and no host was given".into(),
                        )));
                    };
                    host.encode(*codec, value, &hs)
                        .map_err(|m| err(ErrorKind::Invalid(m)))?
                };
                self.encode_node(storage, &stored, frame, index, order)
            }
            Node::Enum { id } => {
                let Body::Enum(plan) = &self.prog.types[*id].body else {
                    unreachable!()
                };
                let raw = match value {
                    Value::Enum(e) => {
                        // A name that names a variant must agree with the
                        // value; another name (a flag combination) is
                        // judged by its value.
                        if let Some(name) = &e.variant
                            && plan
                                .variants
                                .iter()
                                .any(|(n, v)| n == name && *v != e.value)
                        {
                            return Err(wrong(format!(
                                "`{name}` = {} is not a variant of `{}`",
                                e.value, self.prog.types[*id].name
                            )));
                        }
                        e.value
                    }
                    Value::Int(v) => *v,
                    Value::Str(name) => match plan.variants.iter().find(|(n, _)| **n == **name) {
                        Some((_, v)) => *v,
                        None => {
                            return Err(wrong(format!(
                                "`{name}` is not a variant of `{}`",
                                self.prog.types[*id].name
                            )));
                        }
                    },
                    other => {
                        return Err(wrong(format!(
                            "expected an enum value, found {}",
                            other.kind()
                        )));
                    }
                };
                if plan.value(raw).is_none() {
                    return Err(constraint(format!(
                        "{raw} is not a value of enum `{}`",
                        self.prog.types[*id].name
                    )));
                }
                if plan.packed {
                    let bits =
                        scalar::int_to_raw(&Value::Int(raw), plan.repr.bits, plan.repr.signed)
                            .ok_or_else(|| {
                                constraint(format!("{raw} does not fit {} bits", plan.repr.bits))
                            })?;
                    self.cur.w.write_bits(bits, plan.repr.bits)
                } else {
                    self.write_int(plan.repr, &Value::Int(raw), order)
                }
            }
            Node::Match { selector, arms } => {
                let key = self.eval_now(selector, frame, index)?;
                let arm = arms
                    .iter()
                    .find(|(p, _)| p.as_ref().is_none_or(|p| values_equal(p, &key)));
                match arm {
                    Some((_, node)) => self.encode_node(node, value, frame, index, order),
                    None => Err(wrong(format!("no match arm for {key}"))),
                }
            }
            Node::Framed { inner, frame: f } => {
                self.encode_framed(inner, f, value, frame, index, order)
            }
        }
    }

    /// Encode `inner` into a new address space, finish it, and write its
    /// bytes (through the codec) here.
    #[allow(clippy::too_many_arguments)]
    fn encode_space(
        &mut self,
        codec: Option<crate::schema::Codec>,
        inner: &'p Node,
        value: &Value,
        frame: &FrameRef<'p>,
        index: Option<u64>,
        order: Order,
        cell: Option<SpaceCell>,
    ) -> Result<(), Error> {
        let id = self.next_level;
        self.next_level += 1;
        // The same space of the document, by identity: written over its
        // original contents, and its objects keep their addresses.
        let doc_space = match (&self.document, self.owner) {
            (Some(d), owner) if owner != Owner::Fresh => {
                d.spaces.get(&(owner, self.vpath.clone())).copied()
            }
            _ => None,
        };
        let mut w = match doc_space {
            Some(ds) => Writer::over(
                self.document.as_ref().expect("mapped").contents[ds]
                    .0
                    .to_vec(),
                self.limits.max_input_size,
            ),
            None => Writer::new(self.limits.max_input_size),
        };
        w.bit_order = self.cur.w.bit_order;
        if let Some(c) = &cell {
            *c.borrow_mut() = SpaceState::Open(id);
        }
        let mut level = Level::new(id, w, cell.clone());
        level.doc_space = doc_space;
        let stored_as_is = matches!(codec, None | Some(crate::schema::Codec::Reverse));
        level.origin = self
            .cur
            .origin
            .filter(|_| stored_as_is)
            .map(|o| o + self.cur.w.pos.div_ceil(8) * 8);
        let outer = std::mem::replace(&mut self.cur, level);
        self.outer.push(outer);
        // A pool left out is empty apart from what is allocated into it.
        let empty = Value::bytes(Vec::new());
        let value = if value.is_none() && matches!(inner, Node::Bytes) {
            &empty
        } else {
            value
        };
        let result = self
            .encode_node(inner, value, frame, index, order)
            .and_then(|()| self.finish_level());
        let level = std::mem::replace(&mut self.cur, self.outer.pop().expect("pushed above"));
        if let Some(c) = &cell {
            *c.borrow_mut() = SpaceState::Closed;
        }
        result?;
        let bytes = level.w.into_bytes();
        let stored = match (codec, doc_space) {
            (None, _) => bytes,
            // Unchanged contents keep their original stored form: a
            // codec need not reproduce the bytes it was read from.
            (Some(_), Some(ds))
                if self
                    .document
                    .as_ref()
                    .is_some_and(|d| d.contents[ds].0[..] == bytes[..]) =>
            {
                self.document.as_ref().expect("mapped").contents[ds]
                    .1
                    .to_vec()
            }
            (Some(codec), _) => crate::codec::encode(codec, &bytes),
        };
        self.write_limited(&stored)
    }

    /// The stored bytes of a gathered space's value: encoded as its own
    /// address space, then through its codec.
    fn gather_bytes(
        &mut self,
        g: &'p GatherNode,
        value: &Value,
        frame: &FrameRef<'p>,
        order: Order,
    ) -> Result<Vec<u8>, Error> {
        let args = self.eval_args(&g.args, frame, None)?;
        let id = self.next_level;
        self.next_level += 1;
        let document = self.document.clone();
        let original = document.as_ref().and_then(|d| {
            let ds = *d.spaces.get(&(self.owner, self.vpath.clone()))?;
            let (content, stored) = &d.contents[ds];
            Some((ds, content, stored, d.extents[ds]))
        });
        let mut w = match original {
            Some((_, content, ..)) => Writer::over(content.to_vec(), self.limits.max_input_size),
            None => Writer::new(self.limits.max_input_size),
        };
        w.bit_order = self.cur.w.bit_order;
        let mut level = Level::new(id, w, None);
        level.doc_space = original.map(|(ds, ..)| ds);
        let outer = std::mem::replace(&mut self.cur, level);
        self.outer.push(outer);
        let result = self
            .encode_type(g.target, args, value, order)
            .and_then(|()| self.finish_level());
        let level = std::mem::replace(&mut self.cur, self.outer.pop().expect("pushed above"));
        result?;
        let mut w = level.w;
        // A value that got shorter leaves nothing of its old end behind.
        if let Some((_, content, _, extent)) = original
            && extent == content.len() as u64
        {
            w.trim();
        }
        let bytes = w.into_bytes();
        Ok(match (g.codec, original) {
            (None, _) => bytes,
            (Some(_), Some((_, content, stored, _))) if content[..] == bytes[..] => stored.to_vec(),
            (Some(codec), _) => crate::codec::encode(codec, &bytes),
        })
    }

    /// Give a piece of a gathered space its share of the space's bytes.
    fn fill_piece(&mut self, gslot: usize, slot: usize, frame: &FrameRef<'p>) -> Result<(), Error> {
        let plan = frame.borrow().plan();
        let Node::Gather(g) = &plan.fields[gslot].node else {
            unreachable!()
        };
        let piece = g
            .pieces
            .iter()
            .find(|p| matches!(p, CPiece::Field(s) | CPiece::Follow { slot: s, .. } if *s == slot))
            .expect("planned");
        let Some(gi) = frame
            .borrow()
            .gathers
            .iter()
            .position(|(s, ..)| *s == gslot)
        else {
            return Err(wrong(format!(
                "the gathered space `{}` this piece holds has no value",
                plan.fields[gslot].name
            )));
        };
        let value = match piece {
            CPiece::Field(_) => {
                // A sized piece holds as much as its size says; an
                // unsized one holds the rest.
                let take = match &plan.fields[slot].node {
                    Node::Framed {
                        frame: CFrame::Size(e),
                        ..
                    } => Some(
                        to_u64(&self.eval_now(e, frame, None)?, "the piece size")
                            .map_err(from_eval)? as usize,
                    ),
                    Node::Bytes => None,
                    _ => {
                        return Err(err(ErrorKind::Unsupported(
                            "a piece of a gathered space is `bytes` or `bytes size n`".into(),
                        )));
                    }
                };
                let mut f = frame.borrow_mut();
                let (_, data, used) = &mut f.gathers[gi];
                let remaining = data.len() - *used;
                let n = take.unwrap_or(remaining);
                if n > remaining {
                    return Err(constraint(format!(
                        "the piece holds {n} bytes, but only {remaining} of the gathered space remain"
                    )));
                }
                let chunk = data[*used..*used + n].to_vec();
                *used += n;
                Value::bytes(chunk)
            }
            CPiece::Follow {
                content,
                next,
                chunk,
                ..
            } => {
                let size = to_u64(&self.eval_now(chunk, frame, None)?, "the chunk size")
                    .map_err(from_eval)? as usize;
                if size == 0 {
                    return Err(wrong("the chunk size is zero"));
                }
                let rest = {
                    let mut f = frame.borrow_mut();
                    let (_, data, used) = &mut f.gathers[gi];
                    let rest = data[*used..].to_vec();
                    *used = data.len();
                    rest
                };
                let given = frame.borrow().values[slot].clone();
                // An unchanged chain keeps its objects, and so its pages.
                if self.chain_holds(&given, content, next, &rest) {
                    given
                } else {
                    let mut link = Value::None;
                    for piece in rest.chunks(size).rev() {
                        link = StructValue::new()
                            .with(content, Value::bytes(piece.to_vec()))
                            .with(next, link)
                            .into();
                    }
                    link
                }
            }
        };
        let mut f = frame.borrow_mut();
        f.values[slot] = value;
        f.given[slot] = true;
        f.known[slot] = true;
        Ok(())
    }

    /// Whether a document's chain already holds exactly `data`.
    fn chain_holds(&self, link: &Value, content: &str, next: &str, data: &[u8]) -> bool {
        let Some(doc) = &self.document else {
            return false;
        };
        let mut link = link.clone();
        let mut offset = 0;
        let mut steps = 0;
        while let Value::Ref(ObjectId(id)) = link {
            let id = doc.canonical.get(id).copied().unwrap_or(id);
            let Some(Some((value, _))) = doc.objects.get(id) else {
                return false;
            };
            let Some(Value::Bytes(piece)) = value.get(content) else {
                return false;
            };
            if !data[offset..].starts_with(piece) || steps > doc.objects.len() {
                return false;
            }
            offset += piece.len();
            steps += 1;
            link = value.get(next).cloned().unwrap_or(Value::None);
        }
        link.is_none() && offset == data.len()
    }

    /// A gathered space's own position holds nothing; its pieces must
    /// have taken all of its bytes.
    fn finish_gather(&mut self, slot: usize, frame: &FrameRef<'p>) -> Result<(), Error> {
        let mut f = frame.borrow_mut();
        if let Some((_, data, used)) = f.gathers.iter().find(|(s, ..)| *s == slot)
            && *used != data.len()
        {
            return Err(constraint(format!(
                "the pieces hold {used} of the gathered space's {} bytes",
                data.len()
            )));
        }
        let at = self.cur.w.pos;
        f.spans[slot] = Some((at, at));
        f.known[slot] = true;
        Ok(())
    }

    /// Reserve a reference's storage and allocate its object.
    fn encode_ref(
        &mut self,
        node: &'p RefNode,
        value: &Value,
        frame: &FrameRef<'p>,
        index: Option<u64>,
        order: Order,
    ) -> Result<(), Error> {
        if value.is_none() {
            return match node.null {
                Some(null) => self.write_int(node.storage, &Value::Int(null), order),
                None => Err(wrong(
                    "the reference has no null value, so it needs an object",
                )),
            };
        }
        let base = match &node.base {
            Some(b) => self
                .eval_now(b, frame, index)?
                .as_int()
                .ok_or_else(|| wrong("the base is not an integer"))?,
            None => 0,
        };
        let dest = match node.space {
            None => Dest::Level(self.cur.id),
            Some(r) => {
                let cell = space_cell(&frame.borrow(), r);
                if *cell.borrow() == SpaceState::Closed {
                    return Err(err(ErrorKind::Unsupported(
                        "the reference points into a space that is already written; declare references before the space they point into".into(),
                    )));
                }
                Dest::Cell(cell)
            }
        };
        let unit = match &node.unit {
            Some(u) => {
                to_u64(&self.eval_now(u, frame, index)?, "the unit").map_err(from_eval)? as i128
            }
            None => 1,
        };
        if unit == 0 {
            return Err(wrong("the reference's unit is zero"));
        }
        let args = self.eval_args(&node.args, frame, index)?;
        let object = self.object_for(node, value, args, dest, order, (base, unit))?;
        if node.storage.bits.is_multiple_of(8) {
            self.cur.w.align();
        }
        let start_bit = self.cur.w.pos;
        self.cur.w.reserve(node.storage.bits as u64)?;
        self.cur.pointers.push(PointerPatch {
            start_bit,
            storage: node.storage,
            order: order.0,
            bit_order: self.cur.w.bit_order,
            base,
            unit,
            object,
            applied: false,
        });
        Ok(())
    }

    /// The allocated object a reference value stands for: a document
    /// object (shared by every reference to it), or an inline value,
    /// stored once per equal value.
    fn object_for(
        &mut self,
        node: &'p RefNode,
        value: &Value,
        args: EArgs,
        dest: Dest,
        order: Order,
        (base, unit): (i128, i128),
    ) -> Result<usize, Error> {
        let (value, preferred, document_id) = match value {
            Value::Ref(ObjectId(id)) => {
                let id = &self
                    .document
                    .as_ref()
                    .and_then(|d| d.canonical.get(*id).copied())
                    .unwrap_or(*id);
                if let Some(&existing) = self.document_map.get(id) {
                    return Ok(existing);
                }
                let Some((v, (space, address, size))) = self
                    .document
                    .as_ref()
                    .and_then(|d| d.objects.get(*id).cloned().flatten())
                else {
                    return Err(wrong(format!(
                        "@{id} is not an object of the document being encoded"
                    )));
                };
                (v, Some((space, address, size)), Some(*id))
            }
            other => (other.clone(), None, None),
        };
        let (doc_space, preferred) = match preferred {
            Some((space, address, size)) => (Some(space), Some((address, size))),
            None => (None, None),
        };
        if node.intern
            && document_id.is_none()
            && let Some(i) = self.objects.iter().position(|o| {
                o.intern
                    && o.document_id.is_none()
                    && o.target == node.target
                    && same_dest(&o.dest, &dest)
                    && o.args.values.len() == args.values.len()
                    && o.args
                        .values
                        .iter()
                        .zip(&args.values)
                        .all(|(a, b)| values_equal(a, b))
                    && values_equal(&o.value, &value)
            })
        {
            return Ok(i);
        }
        if self.objects.len() as u64 >= self.limits.max_collection_size {
            return Err(err(ErrorKind::Limit {
                limit: "max_collection_size",
                max: self.limits.max_collection_size,
                actual: self.objects.len() as u64 + 1,
            }));
        }
        self.objects.push(EObject {
            target: node.target,
            args,
            value,
            dest,
            order: order.0,
            bit_order: self.cur.w.bit_order,
            align: node.align.unwrap_or(1),
            intern: node.intern,
            base,
            unit,
            preferred,
            doc_space,
            address: None,
            document_id,
        });
        let i = self.objects.len() - 1;
        if let Some(d) = document_id {
            self.document_map.insert(d, i);
        }
        Ok(i)
    }

    /// Place the objects allocated into the current space; returns
    /// whether any was placed.
    fn place_objects(&mut self) -> Result<bool, Error> {
        // Objects with a previous address go back first, so new and
        // grown objects cannot take their places.
        let mut placed = false;
        for with_address in [true, false] {
            let mut i = 0;
            while i < self.objects.len() {
                let o = &self.objects[i];
                let mine = o.address.is_none()
                    && o.preferred.is_some() == with_address
                    && match &o.dest {
                        Dest::Level(l) => *l == self.cur.id,
                        Dest::Cell(c) => self
                            .cur
                            .cell
                            .as_ref()
                            .is_some_and(|mine| Rc::ptr_eq(mine, c)),
                    };
                if mine {
                    self.place_object(i)?;
                    placed = true;
                }
                i += 1;
            }
        }
        Ok(placed)
    }

    fn place_object(&mut self, i: usize) -> Result<(), Error> {
        let (target, order, bit_order, align, base, unit) = {
            let o = &self.objects[i];
            (o.target, o.order, o.bit_order, o.align, o.base, o.unit)
        };
        // Its old address applies only in the space it was read from.
        let preferred = self.objects[i].preferred.filter(|_| {
            self.objects[i].doc_space.is_some() && self.objects[i].doc_space == self.cur.doc_space
        });
        let owner = match self.objects[i].document_id {
            Some(d) => Owner::Object(d),
            None => Owner::Fresh,
        };
        let saved_path = (
            std::mem::replace(&mut self.owner, owner),
            std::mem::take(&mut self.vpath),
        );
        let value = self.objects[i].value.clone();
        let type_name = self.prog.types[target].name.clone();
        let saved_depth = std::mem::replace(&mut self.depth, 0);
        // Where the document read it, if it still fits there: an object
        // that grew, or would overlap data already written, moves.
        if let Some((at, size)) = preferred {
            let marks = (
                self.cur.patches.len(),
                self.cur.placements.len(),
                self.cur.deferred.len(),
                self.cur.pointers.len(),
                self.objects.len(),
            );
            self.cur.w.begin_trial();
            self.objects[i].address = Some(at);
            self.cur.w.pos = at * 8;
            self.cur.w.bit_order = bit_order;
            let args = std::mem::take(&mut self.objects[i].args);
            let result = self.encode_type(target, clone_args(&args), &value, Order(order));
            self.objects[i].args = args;
            let fits = self.cur.w.pos.div_ceil(8) <= at + size;
            match result {
                Ok(()) if fits => {
                    self.cur.w.commit_trial();
                    self.depth = saved_depth;
                    (self.owner, self.vpath) = saved_path;
                    return Ok(());
                }
                _ => {
                    self.cur.w.rollback_trial();
                    self.cur.patches.truncate(marks.0);
                    self.cur.placements.truncate(marks.1);
                    self.cur.deferred.truncate(marks.2);
                    self.cur.pointers.truncate(marks.3);
                    self.objects.truncate(marks.4);
                    self.document_map.retain(|_, v| *v < marks.4);
                    self.objects[i].address = None;
                }
            }
        }
        let at = allocation_address(self.cur.w.buf.len() as u64, align, base, unit).ok_or_else(
            || {
                err(ErrorKind::Unsupported(format!(
                    "no address satisfies both the alignment {align} and the unit {unit}"
                )))
            },
        )?;
        self.objects[i].address = Some(at);
        self.cur.w.pos = at * 8;
        self.cur.w.bit_order = bit_order;
        let args = std::mem::take(&mut self.objects[i].args);
        let result = self.encode_type(target, clone_args(&args), &value, Order(order));
        self.objects[i].args = args;
        self.depth = saved_depth;
        (self.owner, self.vpath) = saved_path;
        result.map_err(|e| e.within(&format!("<{type_name}>")))
    }

    fn write_int(&mut self, t: IntType, value: &Value, order: Order) -> Result<(), Error> {
        let raw = int_raw(t, value)?;
        if t.bits.is_multiple_of(8) {
            let o = if t.bits == 8 {
                ByteOrder::Big
            } else {
                order.get(t.byte_order)?
            };
            let nbytes = t.bits as usize / 8;
            let bytes = if o == ByteOrder::Big {
                raw.to_be_bytes()
            } else {
                raw.to_le_bytes()
            };
            let bytes = if o == ByteOrder::Big {
                &bytes[16 - nbytes..]
            } else {
                &bytes[..nbytes]
            };
            self.cur.w.write_bytes(bytes)
        } else {
            self.cur.w.write_bits(raw, t.bits)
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
        self.cur.w.write_bytes(bytes)
    }

    /// The size `inner` takes here, by encoding it into a space of its
    /// own and undoing what that allocated.
    fn measure_inner(
        &mut self,
        inner: &'p Node,
        value: &Value,
        frame: &FrameRef<'p>,
        index: Option<u64>,
        order: Order,
    ) -> Result<u64, Error> {
        let mut level = Level::new(
            self.next_level,
            Writer::new(self.limits.max_input_size),
            None,
        );
        self.next_level += 1;
        level.w.bit_order = self.cur.w.bit_order;
        let cell = self.field_space.clone();
        let objects = self.objects.len();
        // Objects waiting for the space are placed in it when it is written.
        let waiting: Vec<usize> = match &cell {
            Some(_) => (0..objects)
                .filter(|&i| self.objects[i].address.is_none())
                .collect(),
            None => Vec::new(),
        };
        let outer = std::mem::replace(&mut self.cur, level);
        self.outer.push(outer);
        let result = self.encode_node(inner, value, frame, index, order);
        let level = std::mem::replace(&mut self.cur, self.outer.pop().expect("pushed above"));
        self.objects.truncate(objects);
        self.document_map.retain(|_, i| *i < objects);
        for i in waiting {
            self.objects[i].address = None;
        }
        if let Some(c) = &cell {
            *c.borrow_mut() = SpaceState::NotYet;
        }
        self.field_space = cell;
        result?;
        Ok(level.w.byte_pos())
    }

    /// An encoder for a part of what this one encodes. Frames of this
    /// one's levels have no bytes there.
    fn scratch(&self) -> Encoder<'p> {
        let mut scratch = Encoder::new(self.prog, self.limits).with_host(self.host.clone());
        scratch.cur.id = self.next_level;
        scratch.next_level = self.next_level + 1;
        scratch
    }

    fn encode_framed(
        &mut self,
        inner: &'p Node,
        f: &'p CFrame,
        value: &Value,
        frame: &FrameRef<'p>,
        index: Option<u64>,
        order: Order,
    ) -> Result<(), Error> {
        match f {
            CFrame::Size(size) => {
                let size = self.eval(size, frame, index);
                self.cur.w.align();
                let start = self.cur.w.byte_pos();
                self.encode_node(inner, value, frame, index, order)?;
                self.cur.w.align();
                let actual = self.cur.w.byte_pos() - start;
                match size {
                    Ok(v) => {
                        let expected = to_u64(&v, "the size").map_err(from_eval)?;
                        if expected != actual {
                            return Err(
                                err(ErrorKind::RegionMismatch { expected, actual }).at(start)
                            );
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
                let size =
                    to_u64(&self.eval_now(size, frame, index)?, "the size").map_err(from_eval)?;
                let raw = match (inner, value) {
                    (Node::Bytes, Value::Bytes(b)) => b.to_vec(),
                    (Node::Str(enc), Value::Str(s)) => {
                        scalar::encode_text(s, *enc).map_err(wrong)?
                    }
                    (Node::Str(_), v) => {
                        return Err(wrong(format!("expected a string, found {}", v.kind())));
                    }
                    (_, v) => return Err(wrong(format!("expected bytes, found {}", v.kind()))),
                };
                if raw.len() as u64 > size {
                    return Err(constraint(format!(
                        "{} bytes do not fit the {size}-byte padded field",
                        raw.len()
                    )));
                }
                if raw.last() == Some(pad) {
                    return Err(constraint(format!(
                        "the value ends with the pad byte {pad}, so decoding would strip it; it cannot round-trip"
                    )));
                }
                let mut out = raw;
                out.resize(size as usize, *pad);
                self.cur.w.write_bytes(&out)
            }
            CFrame::Prefix(prefix) => {
                if let Some(bits) = self.prog.fixed_bits(prefix) {
                    // Reserve the prefix, write the data, then fill it in.
                    self.cur.w.align();
                    let at = self.cur.w.pos;
                    let saved_order = self.cur.w.bit_order;
                    self.cur.w.reserve(bits)?;
                    let start = self.cur.w.byte_pos();
                    self.encode_node(inner, value, frame, index, order)?;
                    self.cur.w.align();
                    let len = Value::Int((self.cur.w.byte_pos() - start) as i128);
                    self.write_over(at, prefix, &len, saved_order, order, frame)
                } else {
                    // A varint prefix's width depends on the length:
                    // measure the data first, then write both.
                    let size = self.measure_inner(inner, value, frame, index, order)?;
                    let len = Value::Int(size as i128);
                    self.encode_node(prefix, &len, frame, index, order)?;
                    let start = self.cur.w.byte_pos();
                    self.encode_node(inner, value, frame, index, order)?;
                    self.cur.w.align();
                    if self.cur.w.byte_pos() - start != size {
                        return Err(err(ErrorKind::Unsupported(
                            "the data's size depends on its position, which a varint length prefix cannot accommodate".into(),
                        )));
                    }
                    Ok(())
                }
            }
            CFrame::Terminated { terminator, unit } => {
                self.cur.w.align();
                let start = self.cur.w.byte_pos() as usize;
                self.encode_node(inner, value, frame, index, order)?;
                self.cur.w.align();
                let data = &self.cur.w.buf[start..self.cur.w.byte_pos() as usize];
                if (0..data.len())
                    .step_by(*unit)
                    .any(|i| data[i..].starts_with(terminator))
                {
                    return Err(constraint(format!(
                        "the value contains its terminator {}",
                        Value::bytes(terminator.clone())
                    )));
                }
                self.cur.w.write_bytes(terminator)
            }
        }
    }

    fn encode_array(
        &mut self,
        element: &'p Node,
        count: &'p CCount,
        value: &Value,
        frame: &FrameRef<'p>,
        order: Order,
    ) -> Result<(), Error> {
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
                        return Err(constraint(format!(
                            "the array has {} elements, but its count is {v}",
                            items.len()
                        )));
                    }
                }
                Err(EvalError::Unresolved) => self.defer(frame, e, n.clone(), "count"),
                Err(e) => return Err(from_eval(e)),
            },
            CCount::Prefix(p) => self.encode_node(p, &n, frame, None, order)?,
            CCount::Until(cond) => {
                if items.is_empty() {
                    return Err(constraint(
                        "an `until` array needs at least its final element",
                    ));
                }
                // Decoding stops at the first element the condition
                // accepts, so it must accept the last one and no other.
                // A struct's condition may read fields the value leaves
                // out, so it is decided once the element is written.
                for (i, item) in items.iter().enumerate() {
                    if matches!(item, Value::Struct(_)) {
                        continue;
                    }
                    let stop = self
                        .until_holds(cond, item, frame, i as u64)
                        .map_err(from_eval)?;
                    check_stop(stop, i as u64, i + 1 == items.len())?;
                }
            }
            CCount::Terminated(sentinel) => {
                if let Some(i) = items.iter().position(|x| values_equal(x, sentinel)) {
                    return Err(constraint(format!(
                        "element {i} equals the array's terminator"
                    )));
                }
            }
            CCount::Rest => {}
        }
        let recording = self.layout.is_some();
        // Whole-byte integers are written in one pass. A layout records
        // every element, so it takes the general path.
        if let Node::Int(t) = element
            && t.bits % 8 == 0
            && !recording
        {
            let o = if t.bits == 8 {
                ByteOrder::Big
            } else {
                order.get(t.byte_order)?
            };
            let nbytes = t.bits as usize / 8;
            let mut out = Vec::with_capacity(items.len() * nbytes);
            for (i, item) in items.iter().enumerate() {
                let raw = int_raw(*t, item).map_err(|e| e.within(&format!("[{i}]")))?;
                scalar::push_int(&mut out, raw, nbytes, o);
            }
            self.cur.w.write_bytes(&out)?;
            if let CCount::Terminated(sentinel) = count {
                self.encode_node(element, sentinel, frame, Some(items.len() as u64), order)?;
            }
            return Ok(());
        }
        for (i, item) in items.iter().enumerate() {
            self.vpath.push(Seg::Index(i as u64));
            if recording {
                self.path.push(Arc::from(format!("[{i}]")));
            }
            self.last_frame = None;
            let r = self.encode_node(element, item, frame, Some(i as u64), order);
            if recording {
                self.path.pop();
            }
            self.vpath.pop();
            r.map_err(|e| e.within(&format!("[{i}]")))?;
            if let CCount::Until(cond) = count
                && matches!(item, Value::Struct(_))
            {
                self.check_until(cond, item, frame, i as u64, i + 1 == items.len())?;
            }
        }
        if let CCount::Terminated(sentinel) = count {
            self.encode_node(element, sentinel, frame, Some(items.len() as u64), order)?;
        }
        Ok(())
    }

    /// Check that decoding stops after `item`, the struct just written,
    /// exactly if it is the last element.
    fn check_until(
        &mut self,
        cond: &'p CExpr,
        item: &Value,
        frame: &FrameRef<'p>,
        i: u64,
        last: bool,
    ) -> Result<(), Error> {
        // A host conversion may have written something else.
        let Some(written) = self.last_frame.clone() else {
            let stop = self.until_holds(cond, item, frame, i).map_err(from_eval)?;
            return check_stop(stop, i, last);
        };
        let value = completed(item, &written);
        match self.until_holds(cond, &value, frame, i) {
            Ok(stop) => check_stop(stop, i, last),
            // What it reads is patched later.
            Err(_) if !written.borrow().known.iter().all(|k| *k) => {
                self.defer(frame, cond, Value::Bool(last), "until");
                self.cur.deferred.last_mut().expect("just added").element =
                    Some((item.clone(), written, i));
                Ok(())
            }
            Err(e) => Err(from_eval(e)),
        }
    }

    fn until_holds(
        &self,
        cond: &'p CExpr,
        item: &Value,
        frame: &FrameRef<'p>,
        i: u64,
    ) -> EvalResult<bool> {
        struct WithIt<'a, 'p> {
            inner: Scope<'a, 'p>,
            it: &'a Value,
        }
        impl Facts for WithIt<'_, '_> {
            fn field(&self, slot: usize) -> EvalResult<&Value> {
                self.inner.field(slot)
            }
            fn param(&self, index: usize) -> &Value {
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
            fn here(&self) -> u64 {
                self.inner.here()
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
            fn host(&self) -> Option<(&dyn Host, HostScope)> {
                self.inner.host()
            }
        }
        let f = frame.borrow();
        let scope = WithIt {
            inner: Scope {
                frame: &f,
                frame_ref: Some(frame),
                enc: self,
                index: Some(i),
            },
            it: item,
        };
        truth(&eval(cond, &scope)?)
    }

    /// Write a fixed-width value over bits reserved at `at`.
    fn write_over(
        &mut self,
        at: u64,
        node: &'p Node,
        value: &Value,
        bit_order: BitOrder,
        order: Order,
        frame: &FrameRef<'p>,
    ) -> Result<(), Error> {
        let mut scratch = self.scratch();
        scratch.cur.w.bit_order = bit_order;
        scratch.cur.w.pos = at % 8;
        scratch.encode_node(node, value, frame, None, order)?;
        self.copy_bits(at, &scratch.cur.w, bit_order)
    }

    fn write_int_over(
        &mut self,
        at: u64,
        t: IntType,
        value: &Value,
        bit_order: BitOrder,
        order: Order,
    ) -> Result<(), Error> {
        let mut scratch = self.scratch();
        scratch.cur.w.bit_order = bit_order;
        scratch.cur.w.pos = at % 8;
        scratch.write_int(t, value, order)?;
        self.copy_bits(at, &scratch.cur.w, bit_order)
    }

    /// Copy what `scratch` wrote (from bit `at % 8`) over bits reserved at `at`.
    fn copy_bits(&mut self, at: u64, scratch: &Writer, bit_order: BitOrder) -> Result<(), Error> {
        let bits = scratch.pos - at % 8;
        let src = &scratch.buf;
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
            let byte = &self.cur.w.buf[(d / 8) as usize];
            if (*byte & mask_of(d) != 0) == set {
                continue;
            }
            if self.cur.w.is_shared((d / 8) as usize) {
                return Err(constraint(
                    "a computed value or reference changes, and it shares bytes with another value",
                )
                .at(d / 8));
            }
            let byte = &mut self.cur.w.buf[(d / 8) as usize];
            if set {
                *byte |= mask_of(d);
            } else {
                *byte &= !mask_of(d);
            }
        }
        Ok(())
    }

    /// Append every allocated field after all data written so far.
    fn place_allocated(&mut self) -> Result<bool, Error> {
        let mut next = 0;
        let any = !self.cur.placements.is_empty();
        while next < self.cur.placements.len() {
            let Placement {
                frame,
                slot,
                order,
                bit_order,
                owner,
                vpath,
            } = {
                let p = &self.cur.placements[next];
                Placement {
                    frame: p.frame.clone(),
                    slot: p.slot,
                    order: p.order,
                    bit_order: p.bit_order,
                    owner: p.owner,
                    vpath: p.vpath.clone(),
                }
            };
            let saved = (
                std::mem::replace(&mut self.owner, owner),
                std::mem::replace(&mut self.vpath, vpath),
            );
            next += 1;
            let plan = frame.borrow().plan();
            let field = &plan.fields[slot];
            self.vpath.push(Seg::Field(slot as u32));
            self.path.push(field.name.clone());
            // In a document, the field goes back where it was read if it
            // still fits there; otherwise it is appended.
            let previous = self
                .document
                .as_ref()
                .and_then(|d| d.positions.get(&(self.owner, self.vpath.clone())))
                .copied();
            let mut written = None;
            if let Some((at, size)) = previous.filter(|_| self.cur.doc_space.is_some()) {
                let marks = (
                    self.cur.patches.len(),
                    self.cur.deferred.len(),
                    self.cur.pointers.len(),
                    self.objects.len(),
                );
                self.cur.w.begin_trial();
                self.cur.w.pos = at * 8;
                self.cur.w.bit_order = bit_order;
                let result = self.write_field(field, slot, &frame, Order(order));
                if result.is_ok() && self.cur.w.pos.div_ceil(8) <= at + size {
                    self.cur.w.commit_trial();
                    written = Some((at, Ok(())));
                } else {
                    self.cur.w.rollback_trial();
                    self.cur.patches.truncate(marks.0);
                    self.cur.deferred.truncate(marks.1);
                    self.cur.pointers.truncate(marks.2);
                    self.objects.truncate(marks.3);
                    self.document_map.retain(|_, v| *v < marks.3);
                    frame.borrow_mut().spans[slot] = None;
                }
            }
            let (at, written) = match written {
                Some(w) => w,
                None => {
                    self.cur.w.pos = self.cur.w.buf.len() as u64 * 8;
                    self.cur.w.bit_order = bit_order;
                    (
                        self.cur.w.pos / 8,
                        self.write_field(field, slot, &frame, Order(order)),
                    )
                }
            };
            (self.owner, self.vpath) = saved;
            self.path.pop();
            written.map_err(|e| e.within(&field.name))?;
            // The position must agree with where the field landed,
            // once every computed value is known.
            let actual = frame.borrow().spans[slot].map_or(at, |(s, _)| s / 8);
            let expr = field
                .position
                .as_ref()
                .expect("placements are positioned fields");
            self.cur.deferred.push(Deferred {
                frame: frame.clone(),
                expr,
                actual: Value::Int(actual as i128),
                what: "position",
                path: field.name.to_string(),
                element: None,
                cursor: frame.borrow().cursor,
            });
        }
        // Every placement is done; ones queued while placing these were
        // placed by the same loop.
        self.cur.placements.clear();
        Ok(any)
    }

    fn apply_patches(&mut self) -> Result<(), Error> {
        for i in 0..self.cur.pointers.len() {
            let p = &self.cur.pointers[i];
            if p.applied {
                continue;
            }
            let Some(address) = self.objects[p.object].address else {
                return Err(err(ErrorKind::Unsupported(
                    "a reference inside a space points to an object outside it, which is placed after the space is written".into(),
                )));
            };
            let (start_bit, storage, bit_order, order) =
                (p.start_bit, p.storage, p.bit_order, p.order);
            let offset = address as i128 - p.base;
            if offset % p.unit != 0 {
                return Err(wrong(format!(
                    "the object at {address} is not a whole number of {}-byte units from the reference's base",
                    p.unit
                )));
            }
            let stored = offset / p.unit;
            self.write_int_over(
                start_bit,
                storage,
                &Value::Int(stored),
                bit_order,
                Order(order),
            )
            .map_err(|e| {
                if e.offset.is_some() {
                    return e;
                }
                wrong(format!(
                    "the object's address {address} does not fit the reference's {}-bit storage",
                    storage.bits
                ))
            })?;
            self.cur.pointers[i].applied = true;
        }
        loop {
            let mut progress = false;
            let mut pending = 0;
            for i in 0..self.cur.patches.len() {
                if self.cur.patches[i].applied {
                    continue;
                }
                let (frame, slot) = (self.cur.patches[i].frame.clone(), self.cur.patches[i].slot);
                let plan = frame.borrow().plan();
                let field = &plan.fields[slot];
                let expr = field.value.as_ref().expect("patches are computed fields");
                match self.eval(expr, &frame, None) {
                    Ok(v) => {
                        self.set_computed(&frame, slot, v.clone())
                            .map_err(|e| e.within(&field.name))?;
                        let p = &self.cur.patches[i];
                        let (at, bit_order, order) = (p.start_bit, p.bit_order, p.order);
                        self.write_over(at, &field.node, &v, bit_order, Order(order), &frame)
                            .map_err(|e| e.within(&field.name))?;
                        self.cur.patches[i].applied = true;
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
                    .cur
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
        for d in &self.cur.deferred {
            let end = std::mem::replace(&mut d.frame.borrow_mut().cursor, d.cursor);
            let v = match &d.element {
                Some((item, written, i)) => self
                    .until_holds(d.expr, &completed(item, written), &d.frame, *i)
                    .map(Value::Bool),
                None => self.eval(d.expr, &d.frame, None),
            };
            d.frame.borrow_mut().cursor = end;
            let v = v.map_err(|e| from_eval(e).within_path(&d.path))?;
            if !values_equal(&v, &d.actual) {
                if let Some((_, _, i)) = &d.element {
                    let last = values_equal(&d.actual, &Value::Bool(true));
                    return check_stop(!last, *i, last).map_err(|e| e.within_path(&d.path));
                }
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
            self.path = if self.path.is_empty() {
                path.to_string()
            } else {
                format!("{path}.{}", self.path)
            };
        }
        self
    }
}

/// `item` with the fields it leaves out, as far as `frame`, which wrote
/// it, knows them.
fn completed(item: &Value, frame: &FrameRef<'_>) -> Value {
    let (Value::Struct(given), f) = (item, frame.borrow()) else {
        return item.clone();
    };
    let fields = &f.plan().fields;
    if given
        .iter()
        .any(|(n, _)| !fields.iter().any(|f| &*f.name == n))
    {
        return item.clone();
    }
    let mut out = (**given).clone();
    for (slot, field) in fields.iter().enumerate() {
        if f.known[slot] && !field.anonymous {
            out.insert(&field.name, f.values[slot].clone());
        }
    }
    Value::from(out)
}

/// An `until` array ends at the element that satisfies its condition.
fn check_stop(stop: bool, i: u64, last: bool) -> Result<(), Error> {
    if stop == last {
        return Ok(());
    }
    Err(constraint(if last {
        "the last element does not satisfy the array's `until` condition".to_string()
    } else {
        format!("element {i} satisfies the `until` condition, so decoding would stop there")
    }))
}

fn space_cell(frame: &EFrame<'_>, r: SpaceRef) -> SpaceCell {
    match r {
        SpaceRef::Field(slot) => frame
            .space_cells
            .iter()
            .find(|(s, _)| *s == slot)
            .expect("space slots are planned")
            .1
            .clone(),
        SpaceRef::Param(i) => frame
            .space_params
            .get(i)
            .cloned()
            .flatten()
            .expect("space arguments are supplied"),
    }
}

fn same_dest(a: &Dest, b: &Dest) -> bool {
    match (a, b) {
        (Dest::Level(x), Dest::Level(y)) => x == y,
        (Dest::Cell(x), Dest::Cell(y)) => Rc::ptr_eq(x, y),
        _ => false,
    }
}

fn clone_args(a: &EArgs) -> EArgs {
    EArgs {
        values: a.values.clone(),
        spaces: a.spaces.clone(),
    }
}

/// The first address at or after `end` that is a multiple of `align`
/// and lies a whole number of `unit`s from `base`.
fn allocation_address(end: u64, align: u64, base: i128, unit: i128) -> Option<u64> {
    let mut at = end.div_ceil(align) * align;
    // The two constraints repeat with period lcm(align, unit).
    for _ in 0..(align as i128 * unit).min(1 << 20) {
        if (at as i128 - base).rem_euclid(unit) == 0 {
            return Some(at);
        }
        at += align;
    }
    None
}

/// A `space bytes` field: raw bytes that objects can be allocated into,
/// which may be left out when encoding.
fn is_pool(node: &Node) -> bool {
    match node {
        Node::Space { inner, .. } => matches!(**inner, Node::Bytes),
        Node::Framed { inner, .. } => is_pool(inner),
        _ => false,
    }
}

fn contains_space(node: &Node) -> bool {
    match node {
        Node::Space { .. } | Node::Gather(_) => true,
        Node::Framed { inner, .. } => contains_space(inner),
        _ => false,
    }
}
