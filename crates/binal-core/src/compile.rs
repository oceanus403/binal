//! Schema compilation: checks a [`Schema`] and lowers it to a [`Program`].
//!
//! Every name is resolved here -- fields to slot indices, parameters to
//! parameter indices, type names to type ids, enum variants to
//! constants -- and every expression is type checked, so the runtime
//! never looks a name up and a schema mistake is reported once, with
//! its source position, before any data is touched.
//!
//! Scoping rules (one set, used by decode and encode alike):
//!
//! * Expressions that decide *how to read* a field -- its condition,
//!   position, alignment, frame size, count, bit width, match selector,
//!   type arguments, and `byte_order` directives -- read the struct's
//!   parameters and the fields declared **before** it.
//! * A field's computed value (`=`) and its checks (`where`) are
//!   evaluated once the whole struct is known, so they may read any
//!   field of the struct, including later ones.
//! * `it` names the element just decoded, inside `until`; `index()` is
//!   the element index, inside an array element's type arguments.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::SchemaError;
use crate::schema::*;
use crate::value::{EnumValue, Value};

pub(crate) type TypeId = usize;

/// A compiled schema, ready to decode and encode.
#[derive(Debug)]
pub struct Program {
    pub(crate) types: Vec<CompiledType>,
    by_name: HashMap<String, TypeId>,
    pub(crate) schema: Schema,
}

impl Program {
    pub(crate) fn type_id(&self, name: &str) -> Option<TypeId> {
        self.by_name.get(name).copied()
    }

    /// The schema this program was compiled from.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// The names of the schema's types, in definition order.
    pub fn type_names(&self) -> impl Iterator<Item = &str> {
        self.types.iter().map(|t| &*t.name)
    }
}

#[derive(Debug)]
pub(crate) struct CompiledType {
    pub name: Arc<str>,
    pub params: Vec<Param>,
    pub param_names: Arc<[Arc<str>]>,
    pub body: Body,
}

#[derive(Debug)]
pub(crate) enum Body {
    Struct(StructPlan),
    Enum(EnumPlan),
    Alias(Node),
}

#[derive(Debug)]
pub(crate) struct StructPlan {
    pub members: Vec<MemberPlan>,
    pub fields: Vec<FieldPlan>,
    /// Field names by slot, shared with every frame (for host functions).
    pub names: Arc<[Arc<str>]>,
    /// Slots of fields that are address spaces, which references and
    /// space arguments can name.
    pub space_slots: Vec<usize>,
    /// For each slot that is a piece of a gathered space: that space's slot.
    pub piece_of: Vec<Option<usize>>,
}

#[derive(Debug)]
pub(crate) enum MemberPlan {
    Field(usize),
    /// A `let` binding stored in a hidden slot.
    Let(usize, CExpr),
    Seek(CExpr),
    ByteOrder(CExpr),
    BitOrder(BitOrder),
}

#[derive(Debug)]
pub(crate) struct FieldPlan {
    pub name: Arc<str>,
    pub anonymous: bool,
    pub node: Node,
    pub condition: Option<CExpr>,
    pub position: Option<CExpr>,
    pub align: Option<CExpr>,
    pub value: Option<CExpr>,
    /// Each check with its source text, for error messages.
    pub checks: Vec<(CExpr, String)>,
}

#[derive(Debug)]
pub(crate) struct EnumPlan {
    pub repr: IntType,
    pub packed: bool,
    pub open: bool,
    pub variants: Vec<(Arc<str>, i128)>,
}

impl EnumPlan {
    pub fn value(&self, raw: i128) -> Option<EnumValue> {
        match self.variants.iter().find(|(_, v)| *v == raw) {
            Some((name, _)) => Some(EnumValue {
                value: raw,
                variant: Some(name.clone()),
                ty: None,
            }),
            None if self.open => Some(EnumValue {
                value: raw,
                variant: None,
                ty: None,
            }),
            None => None,
        }
    }
}

/// A compiled type: what the decoder and encoder dispatch on.
#[derive(Debug)]
pub(crate) enum Node {
    Int(IntType),
    Bits {
        width: CExpr,
        signed: bool,
    },
    Float {
        format: FloatFormat,
        byte_order: Option<ByteOrder>,
    },
    Bool,
    Flag,
    VarInt(VarIntKind),
    Bytes,
    Str(Encoding),
    Array {
        element: Box<Node>,
        count: CCount,
    },
    /// A struct or alias, with arguments for its parameters.
    Type {
        id: TypeId,
        args: Vec<CArg>,
    },
    Enum {
        id: TypeId,
    },
    Match {
        selector: CExpr,
        arms: Vec<(Option<Value>, Node)>,
    },
    Framed {
        inner: Box<Node>,
        frame: CFrame,
    },
    Space {
        codec: Option<Codec>,
        inner: Box<Node>,
    },
    Ref(Box<RefNode>),
    /// A gathered space: a field's whole type, occupying no bytes.
    Gather(Box<GatherNode>),
    Either(Vec<Node>),
    Host {
        codec: u32,
        storage: Box<Node>,
    },
}

#[derive(Debug)]
pub(crate) struct GatherNode {
    pub codec: Option<Codec>,
    pub target: TypeId,
    /// Arguments read only parameters and constants: the target is
    /// encoded before the struct's first piece is written.
    pub args: Vec<CArg>,
    pub pieces: Vec<CPiece>,
}

#[derive(Debug)]
pub(crate) enum CPiece {
    Field(usize),
    Follow {
        slot: usize,
        content: Arc<str>,
        next: Arc<str>,
        chunk: CExpr,
    },
}

#[derive(Debug)]
pub(crate) struct RefNode {
    pub storage: IntType,
    pub target: TypeId,
    pub args: Vec<CArg>,
    pub base: Option<CExpr>,
    pub unit: Option<CExpr>,
    pub null: Option<i128>,
    pub space: Option<SpaceRef>,
    pub align: Option<u64>,
    pub intern: bool,
}

/// An argument: a value, or a handle to an address space.
#[derive(Debug)]
pub(crate) enum CArg {
    Value(CExpr),
    Space(SpaceRef),
}

/// Where an address space comes from: a `space` field of the struct
/// (declared anywhere in it), or a `space` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpaceRef {
    Field(usize),
    Param(usize),
}

#[derive(Debug)]
pub(crate) enum CFrame {
    Size(CExpr),
    /// The prefix is an integer or varint node.
    Prefix(Box<Node>),
    Terminated {
        terminator: Vec<u8>,
        unit: usize,
    },
    Padded {
        size: CExpr,
        pad: u8,
    },
}

#[derive(Debug)]
pub(crate) enum CCount {
    Exact(CExpr),
    Prefix(Box<Node>),
    Rest,
    Until(CExpr),
    Terminated(Value),
}

/// An expression's tree: names resolved, types checked.
#[derive(Debug)]
pub(crate) enum Tree {
    Const(Value),
    Field(usize),
    Param(usize),
    It,
    Member(Box<Tree>, Arc<str>),
    Index(Box<Tree>, Box<Tree>),
    Unary(UnaryOp, Box<Tree>),
    Binary(BinaryOp, Box<Tree>, Box<Tree>),
    Cond(Box<Tree>, Box<Tree>, Box<Tree>),
    Sizeof(usize),
    Offsetof(usize),
    Bytesof(Vec<usize>),
    Call(Builtin, Vec<Tree>),
    Host(u32, Vec<Tree>),
}

/// A compiled expression: its tree, and the closure that evaluates it,
/// built once so that evaluation does not walk the tree.
pub(crate) struct CExpr {
    pub(crate) tree: Tree,
    pub(crate) run: crate::eval::Run,
}

impl CExpr {
    pub(crate) fn new(tree: Tree) -> CExpr {
        let run = crate::eval::compile(&tree);
        CExpr { tree, run }
    }
}

impl std::fmt::Debug for CExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.tree.fmt(f)
    }
}

/// The static kind of an expression's value.
#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Int,
    Bool,
    Float,
    Bytes,
    Str,
    Order,
    Struct(TypeId),
    Array(Box<Kind>),
    Enum(TypeId),
    /// A reference: opaque to expressions, since its object is read
    /// after the structure that holds it.
    Ref,
    /// An address space handle (a `space` parameter).
    Space,
    /// Not known statically (a `match` whose arms differ).
    Any,
}

/// Compile a schema, checking it completely.
pub fn compile(schema: &Schema) -> Result<Program> {
    if schema.version != crate::schema::SCHEMA_VERSION {
        return Err(SchemaError::new(format!(
            "this is a version {} schema; this library reads version {}",
            schema.version,
            crate::schema::SCHEMA_VERSION
        )));
    }
    let mut by_name = HashMap::new();
    for (id, def) in schema.types.iter().enumerate() {
        if scalar_name(&def.name) {
            return Err(SchemaError::at(
                def.span,
                format!("`{}` is a built-in type name", def.name),
            ));
        }
        if by_name.insert(def.name.clone(), id).is_some() {
            return Err(SchemaError::at(
                def.span,
                format!("type `{}` is defined more than once", def.name),
            ));
        }
    }
    let mut compiler = Compiler {
        schema,
        by_name: &by_name,
    };
    // An alias that expands to itself without reading anything would
    // never terminate; reject it here.
    for def in &schema.types {
        if let TypeBody::Alias(_) = def.body {
            compiler
                .type_kind(&Type::named(def.name.clone()), &mut Vec::new())
                .map_err(|e| e.or_span(def.span))?;
        }
    }
    let mut types = Vec::with_capacity(schema.types.len());
    for def in &schema.types {
        let body = compiler.type_def(def).map_err(|e| {
            e.or_span(def.span)
                .prefixed(&format!("in type `{}`: ", def.name))
        })?;
        types.push(CompiledType {
            name: def.name.as_str().into(),
            params: def.params.clone(),
            param_names: def
                .params
                .iter()
                .map(|p| Arc::from(p.name.as_str()))
                .collect(),
            body,
        });
    }
    Ok(Program {
        types,
        by_name,
        schema: schema.clone(),
    })
}

fn scalar_name(name: &str) -> bool {
    crate::parse::scalar_type(name).is_some()
        || matches!(name, "str" | "bits" | "sbits" | "match" | "space" | "ref")
}

impl SchemaError {
    fn or_span(mut self, span: Span) -> Self {
        if self.span.is_none() && span.end > 0 {
            self.span = Some(span);
        }
        self
    }

    fn prefixed(mut self, prefix: &str) -> Self {
        if !self.message.starts_with("in ") {
            self.message = format!("{prefix}{}", self.message);
        }
        self
    }
}

struct Compiler<'a> {
    schema: &'a Schema,
    by_name: &'a HashMap<String, TypeId>,
}

/// What an expression may see.
#[derive(Clone)]
struct Scope<'s> {
    params: &'s [Param],
    /// The struct's slots (fields and `let` bindings) with their kinds.
    fields: &'s [Slot],
    /// How many leading `fields` are visible (declared before the
    /// current one), or all of them.
    visible: usize,
    it: Option<Kind>,
    index: bool,
}

type Result<T> = std::result::Result<T, SchemaError>;

/// A named slot of a struct: a field, or a `let` binding.
struct Slot {
    name: String,
    kind: Kind,
    is_let: bool,
    is_space: bool,
    /// The type a reference field points to.
    ref_target: Option<String>,
}

impl Compiler<'_> {
    fn type_def(&mut self, def: &TypeDef) -> Result<Body> {
        let mut seen = Vec::new();
        for p in &def.params {
            if seen.contains(&&p.name) {
                return Err(SchemaError::new(format!(
                    "parameter `{}` is declared twice",
                    p.name
                )));
            }
            seen.push(&p.name);
        }
        let empty_scope = Scope {
            params: &def.params,
            fields: &[],
            visible: 0,
            it: None,
            index: false,
        };
        match &def.body {
            TypeBody::Struct(s) => Ok(Body::Struct(self.struct_plan(&def.params, s)?)),
            TypeBody::Enum(e) => {
                if !def.params.is_empty() {
                    return Err(SchemaError::new("an enum takes no parameters"));
                }
                check_int(&e.repr)?;
                let mut variants: Vec<(Arc<str>, i128)> = Vec::new();
                for v in &e.variants {
                    if variants.iter().any(|(n, _)| **n == *v.name) {
                        return Err(SchemaError::new(format!(
                            "variant `{}` is declared twice",
                            v.name
                        )));
                    }
                    if let Some((other, _)) = variants.iter().find(|(_, x)| *x == v.value) {
                        return Err(SchemaError::new(format!(
                            "variants `{other}` and `{}` have the same value {}",
                            v.name, v.value
                        )));
                    }
                    if !int_fits(&e.repr, v.value) {
                        return Err(SchemaError::new(format!(
                            "variant `{}` = {} does not fit the enum's {}-bit {} representation",
                            v.name,
                            v.value,
                            e.repr.bits,
                            if e.repr.signed { "signed" } else { "unsigned" }
                        )));
                    }
                    variants.push((v.name.as_str().into(), v.value));
                }
                Ok(Body::Enum(EnumPlan {
                    repr: e.repr,
                    packed: e.packed,
                    open: e.open,
                    variants,
                }))
            }
            TypeBody::Alias(ty) => Ok(Body::Alias(self.node(ty, &empty_scope)?)),
        }
    }

    fn struct_plan(&mut self, params: &[Param], s: &Struct) -> Result<StructPlan> {
        // Kinds of every slot, for expressions that read later fields.
        let mut kinds: Vec<Slot> = Vec::new();
        for m in &s.members {
            let (name, span) = match m {
                Member::Field(f) => (&f.name, f.span),
                Member::Let { name, .. } => (name, Span::default()),
                _ => continue,
            };
            if name != "_" && kinds.iter().any(|k| k.name == *name) {
                return Err(
                    SchemaError::at(span, format!("`{name}` is declared twice")).or_span(span)
                );
            }
            if params.iter().any(|p| p.name == *name) {
                return Err(SchemaError::at(
                    span,
                    format!("`{name}` has the same name as a parameter"),
                ));
            }
            let slot = match m {
                Member::Field(f) => Slot {
                    name: f.name.clone(),
                    kind: self
                        .type_kind(&f.ty, &mut Vec::new())
                        .map_err(|e| e.or_span(f.span))?,
                    is_let: false,
                    is_space: is_space_type(&f.ty),
                    ref_target: match &f.ty {
                        Type::Ref(r) => Some(r.target.clone()),
                        _ => None,
                    },
                },
                Member::Let { name, value } => {
                    let scope = Scope {
                        params,
                        fields: &kinds,
                        visible: kinds.len(),
                        it: None,
                        index: false,
                    };
                    let kind = self
                        .expr_kind(value, &scope)
                        .map_err(|e| e.prefixed(&format!("let `{name}`: ")))?;
                    Slot {
                        name: name.clone(),
                        kind,
                        is_let: true,
                        is_space: false,
                        ref_target: None,
                    }
                }
                _ => unreachable!(),
            };
            kinds.push(slot);
        }
        let mut members = Vec::new();
        let mut fields = Vec::new();
        for m in &s.members {
            let before = Scope {
                params,
                fields: &kinds,
                visible: fields.len(),
                it: None,
                index: false,
            };
            match m {
                Member::ByteOrder(e) => members.push(MemberPlan::ByteOrder(self.expr_of(
                    e,
                    &before,
                    &Kind::Order,
                    "byte_order",
                )?)),
                Member::BitOrder(o) => members.push(MemberPlan::BitOrder(*o)),
                Member::Seek(e) => members.push(MemberPlan::Seek(self.expr_of(
                    e,
                    &before,
                    &Kind::Int,
                    "the seek position",
                )?)),
                Member::Let { name, value } => {
                    let expr = self
                        .expr(value, &before)
                        .map_err(|e| e.prefixed(&format!("let `{name}`: ")))?;
                    members.push(MemberPlan::Let(fields.len(), expr));
                    // The slot is hidden: never decoded, never in the output.
                    fields.push(FieldPlan {
                        name: name.as_str().into(),
                        anonymous: true,
                        node: Node::Bytes,
                        condition: None,
                        position: None,
                        align: None,
                        value: None,
                        checks: Vec::new(),
                    });
                }
                Member::Field(f) => {
                    let all = Scope {
                        visible: kinds.len(),
                        ..before.clone()
                    };
                    let plan = self
                        .field(f, &before, &all, &kinds[fields.len()].kind)
                        .map_err(|e| {
                            e.or_span(f.span).prefixed(&format!("field `{}`: ", f.name))
                        })?;
                    members.push(MemberPlan::Field(fields.len()));
                    fields.push(plan);
                }
            }
        }
        let space_slots = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| k.is_space)
            .map(|(i, _)| i)
            .collect();
        let mut piece_of: Vec<Option<usize>> = vec![None; fields.len()];
        for (slot, f) in fields.iter().enumerate() {
            if let Node::Gather(g) = &f.node {
                for p in &g.pieces {
                    let piece = match p {
                        CPiece::Field(s) | CPiece::Follow { slot: s, .. } => *s,
                    };
                    if let Some(other) = piece_of[piece] {
                        return Err(SchemaError::new(format!(
                            "field `{}` is a piece of both `{}` and `{}`",
                            fields[piece].name, fields[other].name, f.name
                        )));
                    }
                    piece_of[piece] = Some(slot);
                }
            }
        }
        let names = fields.iter().map(|f| f.name.clone()).collect();
        Ok(StructPlan {
            members,
            fields,
            names,
            space_slots,
            piece_of,
        })
    }

    fn field(&mut self, f: &Field, before: &Scope, all: &Scope, kind: &Kind) -> Result<FieldPlan> {
        let anonymous = f.is_anonymous();
        if anonymous && f.value.is_none() {
            return Err(SchemaError::new(
                "an anonymous field `_` needs a computed value (`= ...`) so it can be encoded",
            ));
        }
        let node = match &f.ty {
            Type::Space {
                codec,
                inner,
                gather,
            } if !gather.is_empty() => {
                if f.position.is_some() || f.align.is_some() || f.value.is_some() {
                    return Err(SchemaError::new(
                        "a gathered space occupies no bytes, so it takes no `at`, `align`, or `=`",
                    ));
                }
                Node::Gather(Box::new(self.gather(*codec, inner, gather, before)?))
            }
            ty => self.node(ty, before)?,
        };
        let condition = f
            .condition
            .as_ref()
            .map(|e| self.expr_of(e, before, &Kind::Bool, "the condition"))
            .transpose()?;
        let position = f
            .position
            .as_ref()
            .map(|e| self.expr_of(e, before, &Kind::Int, "the position"))
            .transpose()?;
        let align = f
            .align
            .as_ref()
            .map(|e| self.expr_of(e, before, &Kind::Int, "the alignment"))
            .transpose()?;
        let value = f
            .value
            .as_ref()
            .map(|e| self.expr_of(e, all, kind, "the computed value"))
            .transpose()?;
        let checks = f
            .checks
            .iter()
            .map(|e| {
                Ok((
                    self.expr_of(e, all, &Kind::Bool, "a check")?,
                    crate::print::expr(e),
                ))
            })
            .collect::<Result<_>>()?;
        Ok(FieldPlan {
            name: f.name.as_str().into(),
            anonymous,
            node,
            condition,
            position,
            align,
            value,
            checks,
        })
    }

    fn gather(
        &mut self,
        codec: Option<Codec>,
        inner: &Type,
        pieces: &[Piece],
        before: &Scope,
    ) -> Result<GatherNode> {
        let Type::Named { name, args } = inner else {
            return Err(SchemaError::new("a gathered space holds a named type"));
        };
        let target = self.lookup(name)?;
        let def = &self.schema.types[target];
        if args.len() != def.params.len() {
            return Err(SchemaError::new(format!(
                "type `{name}` takes {} argument(s), {} given",
                def.params.len(),
                args.len()
            )));
        }
        let params_only = Scope {
            visible: 0,
            ..before.clone()
        };
        let args = self
            .args(args, &def.params.clone(), &params_only)
            .map_err(|e| {
                e.prefixed("the arguments of a gathered space read only parameters and constants: ")
            })?;
        let field_slot = |name: &str| -> Result<usize> {
            match self.resolve(name, before)? {
                (Tree::Field(slot), _) if !before.fields[slot].is_let => Ok(slot),
                _ => Err(SchemaError::new(format!(
                    "a piece is an earlier field of the struct, and `{name}` is not"
                ))),
            }
        };
        let mut out = Vec::new();
        for p in pieces {
            out.push(match p {
                Piece::Field(name) => {
                    let slot = field_slot(name)?;
                    if before.fields[slot].kind != Kind::Bytes {
                        return Err(SchemaError::new(format!("piece `{name}` must be `bytes`")));
                    }
                    CPiece::Field(slot)
                }
                Piece::Follow {
                    field,
                    content,
                    next,
                    chunk,
                } => {
                    let slot = field_slot(field)?;
                    let target = match &before.fields[slot].ref_target {
                        Some(t) => self.lookup(t)?,
                        None => {
                            return Err(SchemaError::new(format!(
                                "piece `{field}` must be a reference"
                            )));
                        }
                    };
                    let TypeBody::Struct(st) = &self.schema.types[target].body else {
                        return Err(SchemaError::new(format!(
                            "`{field}` must refer to a struct with `{content}` and `{next}` fields"
                        )));
                    };
                    let member = |n: &str| st.fields().find(|f| f.name == n);
                    match member(content).map(|f| self.type_kind(&f.ty, &mut Vec::new())) {
                        Some(Ok(Kind::Bytes)) => {}
                        _ => {
                            return Err(SchemaError::new(format!(
                                "`{}` needs a `bytes` field `{content}`",
                                self.schema.types[target].name
                            )));
                        }
                    }
                    match member(next).map(|f| &f.ty) {
                        Some(Type::Ref(r)) if r.target == self.schema.types[target].name => {}
                        _ => {
                            return Err(SchemaError::new(format!(
                                "`{}` needs a field `{next}` that refers to the next `{}`",
                                self.schema.types[target].name, self.schema.types[target].name
                            )));
                        }
                    }
                    CPiece::Follow {
                        slot,
                        content: content.as_str().into(),
                        next: next.as_str().into(),
                        chunk: self.expr_of(chunk, before, &Kind::Int, "the chunk size")?,
                    }
                }
            });
        }
        Ok(GatherNode {
            codec,
            target,
            args,
            pieces: out,
        })
    }

    fn lookup(&self, name: &str) -> Result<TypeId> {
        self.by_name
            .get(name)
            .copied()
            .ok_or_else(|| SchemaError::new(format!("unknown type `{name}`")))
    }

    fn node(&mut self, ty: &Type, scope: &Scope) -> Result<Node> {
        Ok(match ty {
            Type::Int(t) => {
                check_int(t)?;
                Node::Int(*t)
            }
            Type::Bits { width, signed } => Node::Bits {
                width: self.expr_of(width, scope, &Kind::Int, "the bit width")?,
                signed: *signed,
            },
            Type::Float { format, byte_order } => Node::Float {
                format: *format,
                byte_order: *byte_order,
            },
            Type::Bool => Node::Bool,
            Type::Flag => Node::Flag,
            Type::VarInt(k) => {
                if let VarIntKind::Zigzag { bits: Some(b) } = k
                    && !(2..=128).contains(b)
                {
                    return Err(SchemaError::new(
                        "a zigzag varint is bounded to 2 to 128 bits",
                    ));
                }
                Node::VarInt(*k)
            }
            Type::Bytes => Node::Bytes,
            Type::Str(e) => Node::Str(*e),
            Type::Array { element, count } => {
                let element_scope = Scope {
                    index: true,
                    ..scope.clone()
                };
                let element_node = self.node(element, &element_scope)?;
                let element_kind = self.type_kind(element, &mut Vec::new())?;
                let count = match count {
                    Count::Exact(e) => {
                        CCount::Exact(self.expr_of(e, scope, &Kind::Int, "the count")?)
                    }
                    Count::Prefix(t) => {
                        CCount::Prefix(Box::new(self.int_node(t, scope, "a count prefix")?))
                    }
                    Count::Rest => CCount::Rest,
                    Count::Until(e) => {
                        let until_scope = Scope {
                            it: Some(element_kind),
                            ..scope.clone()
                        };
                        CCount::Until(self.expr_of(
                            e,
                            &until_scope,
                            &Kind::Bool,
                            "the `until` condition",
                        )?)
                    }
                    Count::Terminated(e) => {
                        let value = self.constant(e, scope)?.ok_or_else(|| {
                            SchemaError::new("an array terminator is a constant value")
                        })?;
                        let kind = self.expr_kind(e, scope)?;
                        if !assignable(&kind, &element_kind) {
                            return Err(SchemaError::new(
                                "the array terminator does not have the element type",
                            ));
                        }
                        CCount::Terminated(value)
                    }
                };
                Node::Array {
                    element: Box::new(element_node),
                    count,
                }
            }
            Type::Named { name, args } => {
                let id = self.lookup(name)?;
                let def = &self.schema.types[id];
                if let TypeBody::Enum(_) = def.body {
                    if !args.is_empty() {
                        return Err(SchemaError::new(format!(
                            "enum `{name}` takes no arguments"
                        )));
                    }
                    return Ok(Node::Enum { id });
                }
                if args.len() != def.params.len() {
                    return Err(SchemaError::new(format!(
                        "type `{name}` takes {} argument{}, {} given",
                        def.params.len(),
                        if def.params.len() == 1 { "" } else { "s" },
                        args.len()
                    )));
                }
                let args = self.args(args, &def.params.clone(), scope)?;
                Node::Type { id, args }
            }
            Type::Match { selector, arms } => {
                let selector_kind = self.expr_kind(selector, scope)?;
                let selector = self.expr(selector, scope)?;
                if arms.is_empty() {
                    return Err(SchemaError::new("a match needs at least one arm"));
                }
                let mut compiled = Vec::new();
                for (i, arm) in arms.iter().enumerate() {
                    let pattern = match &arm.pattern {
                        None => {
                            if i + 1 != arms.len() {
                                return Err(SchemaError::new(
                                    "the default arm `_` must be the last arm",
                                ));
                            }
                            None
                        }
                        Some(p) => {
                            let value = self.constant(p, scope)?.ok_or_else(|| {
                                SchemaError::new(
                                    "a match pattern is a constant: a literal or an enum variant",
                                )
                            })?;
                            let kind = self.expr_kind(p, scope)?;
                            if !comparable(&kind, &selector_kind) {
                                return Err(SchemaError::new(
                                    "a match pattern does not have the selector's type",
                                ));
                            }
                            if compiled.iter().any(|(v, _): &(Option<Value>, Node)| {
                                v.as_ref()
                                    .is_some_and(|v| crate::eval::values_equal(v, &value))
                            }) {
                                return Err(SchemaError::new(format!(
                                    "match pattern `{}` appears twice",
                                    crate::print::expr(p)
                                )));
                            }
                            Some(value)
                        }
                    };
                    compiled.push((pattern, self.node(&arm.ty, scope)?));
                }
                Node::Match {
                    selector,
                    arms: compiled,
                }
            }
            Type::Either(arms) => Node::Either(
                arms.iter()
                    .map(|t| self.node(t, scope))
                    .collect::<Result<_>>()?,
            ),
            Type::Host { codec, storage } => Node::Host {
                codec: *codec,
                storage: Box::new(self.node(storage, scope)?),
            },
            Type::Space { gather, .. } if !gather.is_empty() => {
                return Err(SchemaError::new(
                    "a gathered space must be a field's whole type",
                ));
            }
            Type::Space { codec, inner, .. } => Node::Space {
                codec: *codec,
                inner: Box::new(self.node(inner, scope)?),
            },
            Type::Ref(r) => {
                let target = self.lookup(&r.target)?;
                let def = &self.schema.types[target];
                if let TypeBody::Enum(_) = def.body {
                    return Err(SchemaError::new(format!(
                        "a reference points to a struct or type alias, and `{}` is an enum",
                        r.target
                    )));
                }
                if r.args.len() != def.params.len() {
                    return Err(SchemaError::new(format!(
                        "type `{}` takes {} argument(s), {} given",
                        r.target,
                        def.params.len(),
                        r.args.len()
                    )));
                }
                if r.align == Some(0) {
                    return Err(SchemaError::new("a reference's alignment is at least 1"));
                }
                if let Some(n) = r.null
                    && !int_fits(&r.storage, n)
                {
                    return Err(SchemaError::new(format!(
                        "the null value {n} does not fit the reference's storage"
                    )));
                }
                check_int(&r.storage)?;
                Node::Ref(Box::new(RefNode {
                    storage: r.storage,
                    target,
                    args: self.args(&r.args, &def.params.clone(), scope)?,
                    base: r
                        .base
                        .as_ref()
                        .map(|b| self.expr_of(b, scope, &Kind::Int, "the base"))
                        .transpose()?,
                    unit: r
                        .unit
                        .as_ref()
                        .map(|u| self.expr_of(u, scope, &Kind::Int, "the unit"))
                        .transpose()?,
                    null: r.null,
                    space: r
                        .space
                        .as_ref()
                        .map(|n| self.space_ref(n, scope))
                        .transpose()?,
                    align: r.align,
                    intern: r.intern,
                }))
            }
            Type::Framed { inner, frame } => {
                let inner_node = self.node(inner, scope)?;
                let frame = match frame {
                    Frame::Size(e) => {
                        CFrame::Size(self.expr_of(e, scope, &Kind::Int, "the size")?)
                    }
                    Frame::Prefix(t) => {
                        CFrame::Prefix(Box::new(self.int_node(t, scope, "a length prefix")?))
                    }
                    Frame::Terminated(bytes) => {
                        if bytes.is_empty() {
                            return Err(SchemaError::new("a terminator cannot be empty"));
                        }
                        let unit = match inner_node {
                            Node::Str(e) => e.unit(),
                            _ => 1,
                        };
                        if bytes.len() % unit != 0 {
                            return Err(SchemaError::new(format!(
                                "the terminator is {} bytes, not a whole number of {unit}-byte code units",
                                bytes.len()
                            )));
                        }
                        CFrame::Terminated {
                            terminator: bytes.clone(),
                            unit,
                        }
                    }
                    Frame::Padded { size, pad } => {
                        if !matches!(inner_node, Node::Bytes | Node::Str(_)) {
                            return Err(SchemaError::new(
                                "`padded` applies to `bytes` and `str` only",
                            ));
                        }
                        if let Node::Str(e) = inner_node
                            && e.unit() != 1
                        {
                            return Err(SchemaError::new(
                                "`padded` text needs a single-byte encoding; use `size` and strip the padding in a check",
                            ));
                        }
                        CFrame::Padded {
                            size: self.expr_of(size, scope, &Kind::Int, "the padded size")?,
                            pad: *pad,
                        }
                    }
                };
                Node::Framed {
                    inner: Box::new(inner_node),
                    frame,
                }
            }
        })
    }

    fn args(&self, args: &[Expr], params: &[Param], scope: &Scope) -> Result<Vec<CArg>> {
        args.iter()
            .zip(params)
            .map(|(a, p)| {
                if p.kind == ValueKind::Space {
                    let Expr::Name(n) = a else {
                        return Err(SchemaError::new(format!(
                            "argument `{}` is an address space: name a `space` field or parameter",
                            p.name
                        )));
                    };
                    Ok(CArg::Space(self.space_ref(n, scope)?))
                } else {
                    Ok(CArg::Value(self.expr_of(
                        a,
                        scope,
                        &param_kind(p.kind),
                        &format!("argument `{}`", p.name),
                    )?))
                }
            })
            .collect()
    }

    /// A space field (declared anywhere in the struct) or space parameter.
    fn space_ref(&self, name: &str, scope: &Scope) -> Result<SpaceRef> {
        if let Some(i) = scope.params.iter().position(|p| p.name == name) {
            return if scope.params[i].kind == ValueKind::Space {
                Ok(SpaceRef::Param(i))
            } else {
                Err(SchemaError::new(format!(
                    "parameter `{name}` is not a `space` parameter"
                )))
            };
        }
        match scope.fields.iter().position(|k| k.name == name) {
            Some(i) if scope.fields[i].is_space => Ok(SpaceRef::Field(i)),
            Some(_) => Err(SchemaError::new(format!(
                "field `{name}` is not an address space; declare it as `space ...`"
            ))),
            None => Err(SchemaError::new(format!("unknown address space `{name}`"))),
        }
    }

    /// A node that must be an integer (for length and count prefixes).
    fn int_node(&mut self, ty: &Type, scope: &Scope, what: &str) -> Result<Node> {
        match ty {
            Type::Int(t) if t.signed => Err(SchemaError::new(format!("{what} must be unsigned"))),
            Type::Int(_)
            | Type::VarInt(VarIntKind::Uleb128 | VarIntKind::Vlq | VarIntKind::Sqlite) => {
                self.node(ty, scope)
            }
            _ => Err(SchemaError::new(format!(
                "{what} is an unsigned integer type such as `u16` or `uleb128`"
            ))),
        }
    }

    /// The kind of value a type decodes to.
    fn type_kind(&self, ty: &Type, visiting: &mut Vec<TypeId>) -> Result<Kind> {
        Ok(match ty {
            Type::Int(_) | Type::Bits { .. } | Type::VarInt(_) => Kind::Int,
            Type::Float { .. } => Kind::Float,
            Type::Bool | Type::Flag => Kind::Bool,
            Type::Bytes => Kind::Bytes,
            Type::Str(_) => Kind::Str,
            Type::Array { element, .. } => {
                Kind::Array(Box::new(self.type_kind(element, visiting)?))
            }
            Type::Framed { inner, .. } | Type::Space { inner, .. } => {
                self.type_kind(inner, visiting)?
            }
            Type::Ref(_) => Kind::Ref,
            Type::Either(arms) => {
                let mut kinds = arms.iter().map(|t| self.type_kind(t, visiting));
                let first = kinds.next().transpose()?.unwrap_or(Kind::Any);
                let mut result = first;
                for k in kinds {
                    if k? != result {
                        result = Kind::Any;
                    }
                }
                result
            }
            Type::Host { .. } => Kind::Any,
            Type::Named { name, .. } => {
                let id = self.lookup(name)?;
                match &self.schema.types[id].body {
                    TypeBody::Struct(_) => Kind::Struct(id),
                    TypeBody::Enum(_) => Kind::Enum(id),
                    TypeBody::Alias(inner) => {
                        if visiting.contains(&id) {
                            return Err(SchemaError::new(format!(
                                "type alias `{name}` refers to itself"
                            )));
                        }
                        visiting.push(id);
                        let k = self.type_kind(inner, visiting)?;
                        visiting.pop();
                        k
                    }
                }
            }
            Type::Match { arms, .. } => {
                let mut kinds = arms.iter().map(|a| self.type_kind(&a.ty, visiting));
                let first = kinds.next().transpose()?.unwrap_or(Kind::Any);
                let mut result = first;
                for k in kinds {
                    if k? != result {
                        result = Kind::Any;
                    }
                }
                result
            }
        })
    }

    fn expr_of(&self, e: &Expr, scope: &Scope, expected: &Kind, what: &str) -> Result<CExpr> {
        let kind = self.expr_kind(e, scope)?;
        if !assignable(&kind, expected) {
            return Err(SchemaError::new(format!(
                "{what} `{}` is {}, but {} is needed",
                crate::print::expr(e),
                kind_name(&kind),
                kind_name(expected)
            )));
        }
        self.expr(e, scope)
    }

    /// Resolve a name: field, parameter, or `it`.
    fn resolve(&self, name: &str, scope: &Scope) -> Result<(Tree, Kind)> {
        if name == "it" {
            return match &scope.it {
                Some(k) => Ok((Tree::It, k.clone())),
                None => Err(SchemaError::new(
                    "`it` is only available in an array's `until` condition",
                )),
            };
        }
        if let Some(i) = scope.params.iter().position(|p| p.name == name) {
            return Ok((Tree::Param(i), param_kind(scope.params[i].kind)));
        }
        let slot = scope.fields.iter().position(|k| k.name == name);
        match slot {
            Some(i) if i < scope.visible => Ok((Tree::Field(i), scope.fields[i].kind.clone())),
            // The current field is the first one not visible.
            Some(i) if i == scope.visible => Err(SchemaError::new(format!(
                "how field `{name}` is read cannot depend on `{name}` itself"
            ))),
            Some(_) => Err(SchemaError::new(format!(
                "field `{name}` is declared later; only earlier fields are known while this field is read"
            ))),
            None if self.by_name.contains_key(name) => {
                Err(SchemaError::new(format!("`{name}` is a type, not a value")))
            }
            None => Err(SchemaError::new(format!("unknown name `{name}`"))),
        }
    }

    fn field_slot(&self, e: &Expr, scope: &Scope, func: &str) -> Result<usize> {
        match e {
            Expr::Name(n) => match self.resolve(n, scope)? {
                (Tree::Field(slot), _) if scope.fields[slot].is_let => Err(SchemaError::new(
                    format!("`{n}` is a `let` binding, which has no bytes; `{func}` takes fields"),
                )),
                (Tree::Field(slot), _) => Ok(slot),
                _ => Err(SchemaError::new(format!(
                    "`{func}` takes field names of this struct"
                ))),
            },
            _ => Err(SchemaError::new(format!(
                "`{func}` takes field names of this struct, not expressions"
            ))),
        }
    }

    fn variant(&self, ty: &str, variant: &str) -> Result<Option<(Value, Kind)>> {
        let Some(&id) = self.by_name.get(ty) else {
            return Ok(None);
        };
        let TypeBody::Enum(e) = &self.schema.types[id].body else {
            return Ok(None);
        };
        match e.variants.iter().find(|v| v.name == variant) {
            Some(v) => Ok(Some((
                Value::Enum(Box::new(EnumValue {
                    value: v.value,
                    variant: Some(v.name.as_str().into()),
                    ty: Some(ty.into()),
                })),
                Kind::Enum(id),
            ))),
            None => Err(SchemaError::new(format!(
                "enum `{ty}` has no variant `{variant}`"
            ))),
        }
    }

    fn is_variant_ref(&self, base: &Expr, scope: &Scope) -> Option<String> {
        match base {
            Expr::Name(n) if self.resolve(n, scope).is_err() && self.by_name.contains_key(n) => {
                Some(n.clone())
            }
            _ => None,
        }
    }

    /// A constant value, if the expression is a literal or variant.
    fn constant(&self, e: &Expr, scope: &Scope) -> Result<Option<Value>> {
        Ok(match e {
            Expr::Int(v) => Some(Value::Int(*v)),
            Expr::Float(v) => Some(Value::Float(*v)),
            Expr::Bool(b) => Some(Value::Bool(*b)),
            Expr::Bytes(b) => Some(Value::bytes(b.clone())),
            Expr::Str(s) => Some(Value::str(s.as_str())),
            Expr::Unary(UnaryOp::Neg, inner) => match **inner {
                Expr::Int(v) => Some(Value::Int(-v)),
                _ => None,
            },
            Expr::Variant { ty, variant } => self.variant(ty, variant)?.map(|(v, _)| v),
            Expr::Member(base, variant) => match self.is_variant_ref(base, scope) {
                Some(ty) => self.variant(&ty, variant)?.map(|(v, _)| v),
                None => None,
            },
            _ => None,
        })
    }

    fn expr_kind(&self, e: &Expr, scope: &Scope) -> Result<Kind> {
        use BinaryOp::*;
        Ok(match e {
            Expr::Int(_) => Kind::Int,
            Expr::Float(_) => Kind::Float,
            Expr::Bool(_) => Kind::Bool,
            Expr::Bytes(_) => Kind::Bytes,
            Expr::Str(_) => Kind::Str,
            Expr::ByteOrder(_) => Kind::Order,
            Expr::Name(n) => self.resolve(n, scope)?.1,
            Expr::Variant { ty, variant } => {
                self.variant(ty, variant)?
                    .ok_or_else(|| SchemaError::new(format!("`{ty}` is not an enum")))?
                    .1
            }
            Expr::Member(base, name) => {
                if let Some(ty) = self.is_variant_ref(base, scope) {
                    return self
                        .variant(&ty, name)?
                        .map(|(_, k)| k)
                        .ok_or_else(|| SchemaError::new(format!("`{ty}` is not an enum")));
                }
                match self.expr_kind(base, scope)? {
                    Kind::Struct(id) => {
                        let TypeBody::Struct(s) = &self.schema.types[id].body else {
                            unreachable!()
                        };
                        let field = s
                            .fields()
                            .find(|f| f.name == *name && !f.is_anonymous())
                            .ok_or_else(|| {
                                SchemaError::new(format!(
                                    "type `{}` has no field `{name}`",
                                    self.schema.types[id].name
                                ))
                            })?;
                        self.type_kind(&field.ty, &mut Vec::new())?
                    }
                    Kind::Any => Kind::Any,
                    other => {
                        return Err(SchemaError::new(format!(
                            "`.{name}` needs a struct, but the value is {}",
                            kind_name(&other)
                        )));
                    }
                }
            }
            Expr::Index(base, index) => {
                self.expect(index, scope, &Kind::Int, "an index")?;
                match self.expr_kind(base, scope)? {
                    Kind::Array(k) => *k,
                    Kind::Bytes => Kind::Int,
                    Kind::Any => Kind::Any,
                    other => {
                        return Err(SchemaError::new(format!(
                            "indexing needs an array or bytes, but the value is {}",
                            kind_name(&other)
                        )));
                    }
                }
            }
            Expr::Unary(op, inner) => match op {
                UnaryOp::Not => {
                    self.expect(inner, scope, &Kind::Bool, "`!`")?;
                    Kind::Bool
                }
                UnaryOp::Neg | UnaryOp::BitNot => {
                    self.expect(inner, scope, &Kind::Int, "a numeric operator")?;
                    Kind::Int
                }
            },
            Expr::Binary(op, a, b) => match op {
                And | Or => {
                    self.expect(a, scope, &Kind::Bool, "`&&`/`||`")?;
                    self.expect(b, scope, &Kind::Bool, "`&&`/`||`")?;
                    Kind::Bool
                }
                Eq | Ne => {
                    let (ka, kb) = (self.expr_kind(a, scope)?, self.expr_kind(b, scope)?);
                    if !comparable(&ka, &kb) {
                        return Err(SchemaError::new(format!(
                            "`{}` compares {} with {}",
                            crate::print::expr(e),
                            kind_name(&ka),
                            kind_name(&kb)
                        )));
                    }
                    Kind::Bool
                }
                Lt | Le | Gt | Ge => {
                    let (ka, kb) = (self.expr_kind(a, scope)?, self.expr_kind(b, scope)?);
                    let ordered = |k: &Kind| matches!(k, Kind::Int | Kind::Float | Kind::Any);
                    if !ordered(&ka)
                        || !ordered(&kb)
                        || (ka == Kind::Float) != (kb == Kind::Float)
                            && ka != Kind::Any
                            && kb != Kind::Any
                    {
                        return Err(SchemaError::new(format!(
                            "`{}` orders values that are not both numbers of one kind",
                            crate::print::expr(e)
                        )));
                    }
                    Kind::Bool
                }
                _ => {
                    self.expect(a, scope, &Kind::Int, "an arithmetic operator")?;
                    self.expect(b, scope, &Kind::Int, "an arithmetic operator")?;
                    Kind::Int
                }
            },
            Expr::Cond(c, a, b) => {
                self.expect(c, scope, &Kind::Bool, "a `?` condition")?;
                let (ka, kb) = (self.expr_kind(a, scope)?, self.expr_kind(b, scope)?);
                if ka == kb {
                    ka
                } else if assignable(&ka, &kb) {
                    kb
                } else if assignable(&kb, &ka) {
                    ka
                } else {
                    return Err(SchemaError::new(format!(
                        "the branches of `{}` have different types",
                        crate::print::expr(e)
                    )));
                }
            }
            Expr::Call(builtin, args) => self.call_kind(*builtin, args, scope)?,
            Expr::Host { args, .. } => {
                for a in args {
                    self.expr_kind(a, scope)?;
                }
                Kind::Any
            }
        })
    }

    fn expect(&self, e: &Expr, scope: &Scope, kind: &Kind, what: &str) -> Result<()> {
        let k = self.expr_kind(e, scope)?;
        if assignable(&k, kind) {
            Ok(())
        } else {
            Err(SchemaError::new(format!(
                "{what} needs {}, but `{}` is {}",
                kind_name(kind),
                crate::print::expr(e),
                kind_name(&k)
            )))
        }
    }

    fn call_kind(&self, b: Builtin, args: &[Expr], scope: &Scope) -> Result<Kind> {
        use Builtin::*;
        let arity = |n: usize| -> Result<()> {
            if args.len() == n {
                Ok(())
            } else {
                Err(SchemaError::new(format!(
                    "`{}` takes {n} argument{}, {} given",
                    b.name(),
                    if n == 1 { "" } else { "s" },
                    args.len()
                )))
            }
        };
        let what = format!("`{}`", b.name());
        Ok(match b {
            Len => {
                arity(1)?;
                match self.expr_kind(&args[0], scope)? {
                    Kind::Array(_) | Kind::Bytes | Kind::Any => Kind::Int,
                    Kind::Str => {
                        return Err(SchemaError::new(
                            "`len` of a string is ambiguous; use `sizeof(field)` for its encoded size",
                        ));
                    }
                    k => {
                        return Err(SchemaError::new(format!(
                            "`len` needs an array or bytes, but the value is {}",
                            kind_name(&k)
                        )));
                    }
                }
            }
            Sizeof | Offsetof => {
                arity(1)?;
                self.field_slot(&args[0], scope, b.name())?;
                Kind::Int
            }
            Bytesof => {
                if args.is_empty() {
                    return Err(SchemaError::new("`bytesof` takes one or more field names"));
                }
                for a in args {
                    self.field_slot(a, scope, "bytesof")?;
                }
                Kind::Bytes
            }
            Start | InputSize | Here => {
                arity(0)?;
                Kind::Int
            }
            Index => {
                arity(0)?;
                if !scope.index {
                    return Err(SchemaError::new(
                        "`index()` is only available in an array element's type arguments",
                    ));
                }
                Kind::Int
            }
            Rfind | Inflate | Octal => {
                arity(1)?;
                self.expect(&args[0], scope, &Kind::Bytes, &what)?;
                if b == Inflate { Kind::Bytes } else { Kind::Int }
            }
            Zeros => {
                arity(1)?;
                self.expect(&args[0], scope, &Kind::Int, &what)?;
                Kind::Bytes
            }
            Crc8 | Crc16 | Crc16Modbus | Crc32 | Crc32c | Crc64 | Adler32 => {
                arity(1)?;
                self.expect(&args[0], scope, &Kind::Bytes, &what)?;
                Kind::Int
            }
            Min | Max => {
                arity(2)?;
                self.expect(&args[0], scope, &Kind::Int, &what)?;
                self.expect(&args[1], scope, &Kind::Int, &what)?;
                Kind::Int
            }
        })
    }

    /// Lower a type-checked expression and compile it.
    fn expr(&self, e: &Expr, scope: &Scope) -> Result<CExpr> {
        self.tree(e, scope).map(CExpr::new)
    }

    /// Lower a type-checked expression to its tree.
    fn tree(&self, e: &Expr, scope: &Scope) -> Result<Tree> {
        if let Some(v) = self.constant(e, scope)? {
            return Ok(Tree::Const(v));
        }
        Ok(match e {
            Expr::ByteOrder(o) => Tree::Const(Value::Str(match o {
                ByteOrder::Little => "little".into(),
                ByteOrder::Big => "big".into(),
            })),
            Expr::Name(n) => self.resolve(n, scope)?.0,
            Expr::Member(base, name) => {
                Tree::Member(Box::new(self.tree(base, scope)?), name.as_str().into())
            }
            Expr::Index(base, index) => Tree::Index(
                Box::new(self.tree(base, scope)?),
                Box::new(self.tree(index, scope)?),
            ),
            Expr::Unary(op, inner) => Tree::Unary(*op, Box::new(self.tree(inner, scope)?)),
            Expr::Binary(op, a, b) => Tree::Binary(
                *op,
                Box::new(self.tree(a, scope)?),
                Box::new(self.tree(b, scope)?),
            ),
            Expr::Cond(c, a, b) => Tree::Cond(
                Box::new(self.tree(c, scope)?),
                Box::new(self.tree(a, scope)?),
                Box::new(self.tree(b, scope)?),
            ),
            Expr::Call(Builtin::Sizeof, args) => {
                Tree::Sizeof(self.field_slot(&args[0], scope, "sizeof")?)
            }
            Expr::Call(Builtin::Offsetof, args) => {
                Tree::Offsetof(self.field_slot(&args[0], scope, "offsetof")?)
            }
            Expr::Call(Builtin::Bytesof, args) => Tree::Bytesof(
                args.iter()
                    .map(|a| self.field_slot(a, scope, "bytesof"))
                    .collect::<Result<_>>()?,
            ),
            Expr::Call(b, args) => Tree::Call(
                *b,
                args.iter()
                    .map(|a| self.tree(a, scope))
                    .collect::<Result<_>>()?,
            ),
            Expr::Host { function, args } => Tree::Host(
                *function,
                args.iter()
                    .map(|a| self.tree(a, scope))
                    .collect::<Result<_>>()?,
            ),
            Expr::Int(_)
            | Expr::Float(_)
            | Expr::Bool(_)
            | Expr::Bytes(_)
            | Expr::Str(_)
            | Expr::Variant { .. } => unreachable!("constants are folded above"),
        })
    }
}

fn check_int(t: &IntType) -> Result<()> {
    if !(1..=128).contains(&t.bits) {
        return Err(SchemaError::new(format!(
            "an integer is 1 to 128 bits wide, not {}",
            t.bits
        )));
    }
    if t.byte_order.is_some() && (!t.bits.is_multiple_of(8) || t.bits == 8) {
        return Err(SchemaError::new(
            "a byte order applies only to whole-byte integers wider than 8 bits",
        ));
    }
    Ok(())
}

pub(crate) fn int_fits(t: &IntType, v: i128) -> bool {
    if t.signed {
        if t.bits >= 128 {
            return true;
        }
        let half = 1i128 << (t.bits - 1);
        (-half..half).contains(&v)
    } else {
        v >= 0 && (t.bits >= 127 || v < (1i128 << t.bits))
    }
}

fn param_kind(k: ValueKind) -> Kind {
    match k {
        ValueKind::Int => Kind::Int,
        ValueKind::Bool => Kind::Bool,
        ValueKind::Bytes => Kind::Bytes,
        ValueKind::Str => Kind::Str,
        ValueKind::Space => Kind::Space,
        ValueKind::Any => Kind::Any,
    }
}

/// Whether a field's type is an address space, possibly framed.
fn is_space_type(ty: &Type) -> bool {
    match ty {
        // A gathered space is assembled from pieces; nothing is
        // allocated into it.
        Type::Space { gather, .. } => gather.is_empty(),
        Type::Framed { inner, .. } => is_space_type(inner),
        _ => false,
    }
}

/// Whether a value of kind `have` may be used where `want` is needed.
fn assignable(have: &Kind, want: &Kind) -> bool {
    match (have, want) {
        (Kind::Any, _) | (_, Kind::Any) => true,
        // An enum's raw value is an integer.
        (Kind::Enum(_), Kind::Int) => true,
        (Kind::Int, Kind::Enum(_)) => true,
        (Kind::Array(a), Kind::Array(b)) => assignable(a, b),
        _ => have == want,
    }
}

fn comparable(a: &Kind, b: &Kind) -> bool {
    assignable(a, b) || assignable(b, a)
}

fn kind_name(k: &Kind) -> String {
    match k {
        Kind::Int => "an integer".into(),
        Kind::Bool => "a boolean".into(),
        Kind::Float => "a float".into(),
        Kind::Bytes => "bytes".into(),
        Kind::Str => "a string".into(),
        Kind::Order => "a byte order (`little` or `big`)".into(),
        Kind::Struct(_) => "a struct".into(),
        Kind::Array(_) => "an array".into(),
        Kind::Enum(_) => "an enum value".into(),
        Kind::Ref => {
            "a reference (its object is read later, so expressions cannot look into it)".into()
        }
        Kind::Space => "an address space".into(),
        Kind::Any => "a value".into(),
    }
}

impl Program {
    /// The encoded size in bits of every value of `node`, if it is fixed.
    pub(crate) fn fixed_bits(&self, node: &Node) -> Option<u64> {
        self.fixed_bits_at(node, 0)
    }

    fn fixed_bits_at(&self, node: &Node, depth: u32) -> Option<u64> {
        if depth > 64 {
            return None;
        }
        let constant = |e: &CExpr| match &e.tree {
            Tree::Const(Value::Int(n)) if *n >= 0 => Some(*n as u64),
            _ => None,
        };
        match node {
            Node::Int(t) => Some(t.bits as u64),
            Node::Ref(r) => Some(r.storage.bits as u64),
            Node::Bits { width, .. } => constant(width),
            Node::Float { format, .. } => Some(format.bits() as u64),
            Node::Bool => Some(8),
            Node::Flag => Some(1),
            Node::Enum { id } => match &self.types[*id].body {
                Body::Enum(e) => Some(e.repr.bits as u64),
                _ => None,
            },
            Node::Array {
                element,
                count: CCount::Exact(n),
            } => {
                let each = self.fixed_bits_at(element, depth + 1)?;
                // Elements of a whole number of bytes are laid end to end.
                if each % 8 != 0 && !self.starts_bit_packed(element) {
                    return None;
                }
                Some(each * constant(n)?)
            }
            Node::Framed {
                frame: CFrame::Size(n) | CFrame::Padded { size: n, .. },
                ..
            } => constant(n).map(|n| n * 8),
            Node::Type { id, .. } => match &self.types[*id].body {
                Body::Alias(inner) => self.fixed_bits_at(inner, depth + 1),
                Body::Struct(plan) => {
                    let mut bits = 0u64;
                    for m in &plan.members {
                        match m {
                            MemberPlan::BitOrder(_) => return None,
                            MemberPlan::ByteOrder(_) | MemberPlan::Let(..) => {}
                            MemberPlan::Seek(_) => return None,
                            MemberPlan::Field(slot) => {
                                let f = &plan.fields[*slot];
                                // Positioned data lies outside the sequence,
                                // wherever the value puts it.
                                if f.condition.is_some()
                                    || f.align.is_some()
                                    || f.position.is_some()
                                {
                                    return None;
                                }
                                let b = self.fixed_bits_at(&f.node, depth + 1)?;
                                // A whole-byte field after a partial byte
                                // starts at the next byte.
                                if !self.starts_bit_packed(&f.node) {
                                    bits = bits.div_ceil(8) * 8;
                                }
                                bits += b;
                            }
                        }
                    }
                    Some(bits)
                }
                Body::Enum(_) => None,
            },
            Node::Match { arms, .. } => {
                let mut sizes = arms.iter().map(|(_, n)| self.fixed_bits_at(n, depth + 1));
                let first = sizes.next()??;
                sizes.all(|s| s == Some(first)).then_some(first)
            }
            _ => None,
        }
    }

    /// The encoded size in bits of `value` as `node`, when it follows
    /// from the value alone, without encoding it.
    pub(crate) fn value_bits(&self, node: &Node, value: &Value) -> Option<u64> {
        match (node, value) {
            (Node::Bytes, Value::Bytes(b)) => Some(b.len() as u64 * 8),
            (Node::Str(enc), Value::Str(s)) => crate::scalar::encode_text(s, *enc)
                .ok()
                .map(|b| b.len() as u64 * 8),
            (Node::Framed { inner, frame }, _) => match frame {
                // The value must fill a sized region exactly, so the
                // region is as large as the value.
                CFrame::Size(_) => Some(self.value_bits(inner, value)?.div_ceil(8) * 8),
                CFrame::Prefix(p) => {
                    Some(self.fixed_bits(p)? + self.value_bits(inner, value)?.div_ceil(8) * 8)
                }
                CFrame::Terminated { terminator, .. } => Some(
                    self.value_bits(inner, value)?.div_ceil(8) * 8 + terminator.len() as u64 * 8,
                ),
                _ => self.fixed_bits(node),
            },
            (Node::Array { element, count }, Value::Array(items)) => {
                let prefix = match count {
                    CCount::Prefix(p) => self.fixed_bits(p)?,
                    CCount::Exact(_) | CCount::Rest => 0,
                    _ => return None,
                };
                let mut bits = prefix;
                for item in items.iter() {
                    let b = self.value_bits(element, item)?;
                    if b % 8 != 0 {
                        return None;
                    }
                    bits += b;
                }
                Some(bits)
            }
            _ => self.fixed_bits(node),
        }
    }

    /// Whether `node` starts at the current bit position (a bit field)
    /// rather than at the next byte boundary.
    pub(crate) fn starts_bit_packed(&self, node: &Node) -> bool {
        match node {
            Node::Int(t) => t.bits % 8 != 0,
            Node::Ref(r) => r.storage.bits % 8 != 0,
            Node::Bits { .. } | Node::Flag => true,
            Node::Enum { id } => {
                matches!(&self.types[*id].body, Body::Enum(e) if e.packed || e.repr.bits % 8 != 0)
            }
            Node::Array { element, count } => {
                !matches!(count, CCount::Prefix(_)) && self.starts_bit_packed(element)
            }
            Node::Match { arms, .. } => arms.iter().all(|(_, n)| self.starts_bit_packed(n)),
            Node::Type { id, .. } => match &self.types[*id].body {
                Body::Alias(inner) => self.starts_bit_packed(inner),
                Body::Struct(plan) => match plan.members.first() {
                    Some(MemberPlan::Field(slot)) => {
                        let f = &plan.fields[*slot];
                        f.condition.is_none()
                            && f.position.is_none()
                            && f.align.is_none()
                            && self.starts_bit_packed(&f.node)
                    }
                    _ => false,
                },
                Body::Enum(_) => false,
            },
            _ => false,
        }
    }
}
