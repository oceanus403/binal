//! Space codecs: reversible transformations of a space's bytes.

use std::io::{Read, Write};

use crate::schema::Codec;

/// The space's bytes from their stored form, bounded by `limit`.
pub(crate) fn decode(codec: Codec, data: &[u8], limit: u64) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let read = match codec {
        Codec::Reverse => return Ok(data.iter().rev().copied().collect()),
        Codec::Deflate => flate2::read::DeflateDecoder::new(data)
            .take(limit + 1)
            .read_to_end(&mut out),
        Codec::Zlib => flate2::read::ZlibDecoder::new(data)
            .take(limit + 1)
            .read_to_end(&mut out),
    };
    read.map_err(|e| format!("cannot decompress the space: {e}"))?;
    if out.len() as u64 > limit {
        return Err(format!(
            "the decompressed space exceeds the limit max_input_size = {limit}"
        ));
    }
    Ok(out)
}

/// The stored form of a space's bytes.
pub(crate) fn encode(codec: Codec, data: &[u8]) -> Vec<u8> {
    let level = flate2::Compression::default();
    let result = match codec {
        Codec::Reverse => return data.iter().rev().copied().collect(),
        Codec::Deflate => {
            let mut e = flate2::write::DeflateEncoder::new(Vec::new(), level);
            e.write_all(data).and_then(|()| e.finish())
        }
        Codec::Zlib => {
            let mut e = flate2::write::ZlibEncoder::new(Vec::new(), level);
            e.write_all(data).and_then(|()| e.finish())
        }
    };
    result.expect("compressing into memory cannot fail")
}
