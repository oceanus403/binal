//! Inspection: where every field of an input was read, and, for an
//! input that does not decode, which field failed and on which bytes.

use std::fmt::Write;
use std::sync::Arc;

use bytes::Bytes;

use crate::compile::{Program, TypeId};
use crate::error::Error;
use crate::print;
use crate::schema::{Field, Member, TypeBody};
use crate::value::Value;

/// Where one field was read.
#[derive(Clone, Debug)]
pub struct InspectedField {
    /// The field's path, as in an error: `chunks[1].length`. A field of
    /// an object behind a reference starts with the object's type and
    /// address: `<Ifd at 8>.count`.
    pub path: String,
    /// The field's type, as `.binal` text.
    pub ty: String,
    /// The address space it is in: 0 is the input.
    pub space: usize,
    pub start_bit: u64,
    pub end_bit: u64,
    /// Its value, unless it is a struct or an array, or a reference.
    pub value: Option<Value>,
    /// For a reference, the object it refers to: `<Ifd at 8>`.
    pub target: Option<String>,
}

/// The field a decode failed on.
#[derive(Clone, Debug)]
pub struct FailedField {
    pub path: String,
    /// The struct the field belongs to.
    pub struct_name: Arc<str>,
    /// The field as it is declared.
    pub declaration: String,
    pub space: usize,
    /// The bytes it was read from; empty if reading it did not begin.
    pub start: u64,
    pub end: u64,
}

/// What an input holds, as far as it decodes.
#[derive(Clone, Debug)]
pub struct Inspection {
    /// Every field read, in the order of their positions. A field comes
    /// before the fields inside it.
    pub fields: Vec<InspectedField>,
    /// The bytes of every address space.
    pub spaces: Vec<Bytes>,
    /// Why decoding stopped, if it did not finish.
    pub error: Option<Error>,
    /// The field it stopped on, if it stopped on one.
    pub failed: Option<FailedField>,
    /// There were more fields than `max_collection_size`.
    pub truncated: bool,
}

/// What the decoder records while it is inspected.
#[derive(Default)]
pub(crate) struct Trace {
    /// The names of the fields and elements being read.
    pub trail: Vec<Arc<str>>,
    pub fields: Vec<Traced>,
    /// The innermost field that could not be read, and where it ends.
    pub failed: Option<(Traced, u64)>,
    /// The field that was read but broke one of its rules.
    pub broken: std::cell::RefCell<Option<(Traced, u64)>>,
    pub truncated: bool,
}

pub(crate) struct Traced {
    pub path: String,
    pub ty: TypeId,
    pub slot: usize,
    pub space: usize,
    pub start_bit: u64,
    pub end_bit: u64,
    pub value: Option<Value>,
}

impl Trace {
    pub fn path(&self) -> String {
        let mut path = String::new();
        for name in &self.trail {
            if !path.is_empty() && !name.starts_with('[') {
                path.push('.');
            }
            path.push_str(name);
        }
        path
    }
}

/// The declaration of slot `slot` of struct type `id`.
fn declaration(prog: &Program, id: TypeId, slot: usize) -> Option<&Field> {
    let name = &prog.types[id].name;
    let def = prog.schema().types.iter().find(|t| *t.name == **name)?;
    let TypeBody::Struct(s) = &def.body else {
        return None;
    };
    let member = s
        .members
        .iter()
        .filter(|m| matches!(m, Member::Field(_) | Member::Let { .. }))
        .nth(slot)?;
    match member {
        Member::Field(f) => Some(f),
        _ => None,
    }
}

impl Inspection {
    pub(crate) fn new(
        prog: &Program,
        trace: Trace,
        spaces: Vec<Bytes>,
        error: Option<Error>,
        target: impl Fn(usize) -> Option<String>,
    ) -> Self {
        let mut types = std::collections::HashMap::new();
        let mut fields: Vec<InspectedField> = trace
            .fields
            .into_iter()
            .map(|t| InspectedField {
                ty: types
                    .entry((t.ty, t.slot))
                    .or_insert_with(|| {
                        declaration(prog, t.ty, t.slot).map_or(String::new(), |f| print::ty(&f.ty))
                    })
                    .clone(),
                target: match &t.value {
                    Some(Value::Ref(id)) => target(id.0),
                    _ => None,
                },
                path: t.path,
                space: t.space,
                start_bit: t.start_bit,
                end_bit: t.end_bit,
                value: t.value.filter(|v| !matches!(v, Value::Ref(_))),
            })
            .collect();
        // The sort is stable and an enclosing field is recorded first.
        fields.sort_by_key(|f| (f.space, f.start_bit));
        let failed = trace.failed.or(trace.broken.into_inner());
        let failed = failed.filter(|_| error.is_some()).map(|(t, end)| {
            let length = spaces.get(t.space).map_or(0, |s| s.len() as u64);
            FailedField {
                declaration: declaration(prog, t.ty, t.slot)
                    .map_or(String::new(), print::field_decl),
                struct_name: prog.types[t.ty].name.clone(),
                path: t.path,
                space: t.space,
                start: (t.start_bit / 8).min(length),
                end: end.div_ceil(8).min(length),
            }
        });
        Inspection {
            fields,
            spaces,
            error,
            failed,
            truncated: trace.truncated,
        }
    }

    /// The bytes of each address space that no field describes, as
    /// (space, start, end). None are known if there were too many fields
    /// to record.
    pub fn gaps(&self) -> Vec<(usize, u64, u64)> {
        let mut out = Vec::new();
        if self.truncated {
            return out;
        }
        let mut fields = self.fields.iter().peekable();
        for (space, data) in self.spaces.iter().enumerate() {
            let mut at = 0;
            while let Some(f) = fields.next_if(|f| f.space == space) {
                let start = f.start_bit / 8;
                if start > at {
                    out.push((space, at, start));
                }
                at = at.max(f.end_bit.div_ceil(8));
            }
            let end = data.len() as u64;
            if at < end {
                out.push((space, at, end));
            }
        }
        out
    }

    /// The layout as a table: offset, size, field, type, and value, with
    /// the bytes no field describes in their place.
    pub fn layout(&self) -> String {
        let mut rows: Vec<(usize, u64, [String; 5])> = Vec::new();
        for f in &self.fields {
            let bits = f.end_bit - f.start_bit;
            let whole = f.start_bit % 8 == 0 && bits % 8 == 0;
            let (at, size) = if whole {
                (format!("{:08x}", f.start_bit / 8), (bits / 8).to_string())
            } else {
                (
                    format!("{:08x}.{}", f.start_bit / 8, f.start_bit % 8),
                    format!("{bits}b"),
                )
            };
            let value = match (&f.value, &f.target) {
                (Some(v), _) => shorten(v, 40),
                (None, Some(target)) => format!("-> {target}"),
                (None, None) => String::new(),
            };
            rows.push((
                f.space,
                f.start_bit,
                [at, size, f.path.clone(), clip(&f.ty, 40), value],
            ));
        }
        for (space, start, end) in self.gaps() {
            rows.push((
                space,
                start * 8,
                [
                    format!("{start:08x}"),
                    (end - start).to_string(),
                    "(not described)".into(),
                    String::new(),
                    String::new(),
                ],
            ));
        }
        rows.sort_by_key(|(space, at, _)| (*space, *at));
        let header = ["offset", "size", "field", "type", "value"];
        let mut widths = header.map(str::len);
        for (_, _, row) in &rows {
            for (w, cell) in widths.iter_mut().zip(row) {
                *w = (*w).max(cell.chars().count());
            }
        }
        let mut out = String::new();
        let mut line = |cells: [&str; 5]| {
            let text = format!(
                "{:<a$}  {:>b$}  {:<c$}  {:<d$}  {}",
                cells[0],
                cells[1],
                cells[2],
                cells[3],
                cells[4],
                a = widths[0],
                b = widths[1],
                c = widths[2],
                d = widths[3],
            );
            out.push_str(text.trim_end());
            out.push('\n');
        };
        line(header);
        let mut current = 0;
        for (space, _, row) in &rows {
            if *space != current {
                current = *space;
                let size = self.spaces[current].len();
                line(["", "", &format!("space {current} ({size} bytes)"), "", ""]);
            }
            line(row.each_ref().map(String::as_str));
        }
        if self.truncated {
            line(["", "", "(more fields follow)", "", ""]);
        }
        out
    }

    /// Why decoding failed: the error, the declaration of the field it
    /// failed on, and the bytes that field was read from. `None` if it
    /// did not fail.
    pub fn explain(&self) -> Option<String> {
        let error = self.error.as_ref()?;
        let mut out = format!("error: {error}\n");
        let Some(f) = &self.failed else {
            return Some(out);
        };
        let place = if f.space == 0 {
            String::new()
        } else {
            format!(" of space {}", f.space)
        };
        let _ = writeln!(out, "  --> {}", f.path);
        if f.end > f.start {
            let _ = writeln!(out, "      bytes {}..{}{place}", f.start, f.end);
        } else {
            let _ = writeln!(out, "      byte {}{place}", f.start);
        }
        out.push_str("   |\n");
        let _ = writeln!(out, "   | struct {} {{", f.struct_name);
        let _ = writeln!(out, "   |     {},", f.declaration);
        out.push_str("   | }\n   |\n");
        let data = &self.spaces[f.space];
        let first = f.start / 16 * 16;
        let last = f.end.max(f.start + 1);
        for row in 0..4u64 {
            let at = first + row * 16;
            if at >= last || at >= data.len() as u64 {
                break;
            }
            let bytes = &data[at as usize..data.len().min(at as usize + 16)];
            let hex: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
            let marks: String = (at..at + bytes.len() as u64)
                .map(|i| {
                    if i >= f.start && i < f.end {
                        "^^ "
                    } else {
                        "   "
                    }
                })
                .collect();
            let _ = writeln!(out, "   | {at:08x}  {}", hex.join(" "));
            if !marks.trim().is_empty() {
                let _ = writeln!(out, "   |           {}", marks.trim_end());
            }
        }
        if f.start >= data.len() as u64 {
            let _ = writeln!(out, "   | {:08x}  (end of the data)", data.len());
        }
        Some(out)
    }
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max - 3).collect();
    out.push_str("...");
    out
}

/// A value in at most about `max` characters, without printing all of
/// a long one.
fn shorten(v: &Value, max: usize) -> String {
    match v {
        Value::Bytes(b) if b.len() > max => {
            clip(&Value::bytes(b.slice(..max)).to_string(), max - 3) + "..."
        }
        Value::Str(s) if s.len() > max => {
            let head: String = s.chars().take(max).collect();
            clip(&Value::str(head).to_string(), max)
        }
        _ => clip(&v.to_string(), max),
    }
}
