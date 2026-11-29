//! The JSON form of values: lossless, and readable without the schema.
//!
//! | Value            | JSON                                   |
//! |------------------|----------------------------------------|
//! | integer          | number, at full precision              |
//! | float            | number; `{"$float": "nan"}`, `"inf"`, `"-inf"` |
//! | boolean          | `true` / `false`                       |
//! | bytes            | `{"$hex": "0a1b"}`                     |
//! | string           | string                                 |
//! | array            | array                                  |
//! | struct           | object, fields in declaration order    |
//! | enum value       | variant name, or the number if unnamed |
//! | absent           | `null`                                 |
//! | reference        | `{"$ref": 3}` (an object id of a document) |
//! | host object      | `{"$host": null}`: not representable; reading it back is an error |
//!
//! Keys starting with `$` cannot be field names, so the two tagged
//! objects never collide with a struct. An enum value read back from
//! JSON is a string (or number) that the encoder resolves against the
//! enum's variants.

use std::str::FromStr;

use num_bigint::BigInt;
use serde_json::{Map, Number, Value as Json};

use crate::value::{StructValue, Value};

impl Value {
    /// This value in the JSON form.
    pub fn to_json(&self) -> Json {
        match self {
            Value::Int(v) => number(&v.to_string()),
            Value::BigInt(v) => number(&v.to_string()),
            Value::Float(f) if f.is_finite() => {
                Number::from_f64(*f).map_or(Json::Null, Json::Number)
            }
            Value::Float(f) => {
                let text = if f.is_nan() {
                    "nan"
                } else if *f > 0.0 {
                    "inf"
                } else {
                    "-inf"
                };
                tagged("$float", text.into())
            }
            Value::Bool(b) => Json::Bool(*b),
            Value::Bytes(b) => tagged("$hex", b.iter().map(|x| format!("{x:02x}")).collect()),
            Value::Str(s) => Json::String(s.to_string()),
            Value::Array(items) => Json::Array(items.iter().map(Value::to_json).collect()),
            Value::Struct(s) => Json::Object(
                s.iter()
                    .map(|(k, v)| (k.to_string(), v.to_json()))
                    .collect(),
            ),
            Value::Enum(e) => match &e.variant {
                Some(name) => Json::String(name.to_string()),
                None => number(&e.value.to_string()),
            },
            Value::Ref(id) => {
                let mut map = Map::new();
                map.insert("$ref".into(), Json::from(id.0));
                Json::Object(map)
            }
            Value::Host(_) => {
                let mut map = Map::new();
                map.insert("$host".into(), Json::Null);
                Json::Object(map)
            }
            Value::None => Json::Null,
        }
    }

    /// A value from the JSON form.
    pub fn from_json(json: &Json) -> Result<Value, String> {
        Ok(match json {
            Json::Null => Value::None,
            Json::Bool(b) => Value::Bool(*b),
            Json::Number(n) => {
                let text = n.to_string();
                if text.contains(['.', 'e', 'E']) {
                    Value::Float(text.parse().map_err(|_| format!("invalid number {text}"))?)
                } else {
                    Value::from_bigint(
                        BigInt::from_str(&text).map_err(|_| format!("invalid integer {text}"))?,
                    )
                }
            }
            Json::String(s) => Value::str(s.as_str()),
            Json::Array(items) => Value::Array(
                items
                    .iter()
                    .map(Value::from_json)
                    .collect::<Result<_, _>>()?,
            ),
            Json::Object(map) => {
                if let Some(hex) = single(map, "$hex") {
                    let hex = hex.as_str().ok_or("`$hex` takes a string")?;
                    return Ok(Value::bytes(parse_hex(hex)?));
                }
                if let Some(r) = single(map, "$ref") {
                    let id = r.as_u64().ok_or("`$ref` takes an object id")?;
                    return Ok(Value::Ref(crate::value::ObjectId(id as usize)));
                }
                if let Some(f) = single(map, "$float") {
                    return Ok(Value::Float(match f.as_str() {
                        Some("nan") => f64::NAN,
                        Some("inf") => f64::INFINITY,
                        Some("-inf") => f64::NEG_INFINITY,
                        _ => return Err("`$float` is \"nan\", \"inf\", or \"-inf\"".into()),
                    }));
                }
                if let Some(key) = map.keys().find(|k| k.starts_with('$')) {
                    return Err(format!(
                        "unknown tag `{key}`; field names cannot start with `$`"
                    ));
                }
                let mut s = StructValue::new();
                for (k, v) in map {
                    s.insert(k, Value::from_json(v)?);
                }
                Value::from(s)
            }
        })
    }
}

fn number(text: &str) -> Json {
    Json::Number(Number::from_str(text).expect("integers are valid JSON numbers"))
}

fn tagged(key: &str, value: String) -> Json {
    let mut map = Map::new();
    map.insert(key.into(), Json::String(value));
    Json::Object(map)
}

fn single<'a>(map: &'a Map<String, Json>, key: &str) -> Option<&'a Json> {
    if map.len() == 1 { map.get(key) } else { None }
}

fn parse_hex(hex: &str) -> Result<Vec<u8>, String> {
    let digits: Vec<u8> = hex.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !digits.len().is_multiple_of(2) {
        return Err("`$hex` needs an even number of hex digits".into());
    }
    digits
        .chunks(2)
        .map(|pair| {
            let text = std::str::from_utf8(pair).unwrap_or("");
            u8::from_str_radix(text, 16).map_err(|_| format!("`{text}` is not a hex byte"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_losslessly() {
        let big = Value::from_bigint(BigInt::from(u128::MAX) * 3);
        let v = Value::from(
            StructValue::new()
                .with("i", Value::Int(i128::MIN))
                .with("big", big)
                .with("f", 0.1)
                .with("nan", f64::INFINITY)
                .with("b", Value::bytes(vec![0, 255]))
                .with("s", "text")
                .with("a", Value::from(vec![Value::Bool(true), Value::None])),
        );
        let json = v.to_json();
        assert_eq!(json["b"], serde_json::json!({"$hex": "00ff"}));
        let text = serde_json::to_string(&json).unwrap();
        let back = Value::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(back, v);
    }

    #[test]
    fn rejects_unknown_tags() {
        assert!(Value::from_json(&serde_json::json!({"$bytes": "00"})).is_err());
    }
}
