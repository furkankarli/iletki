//! Minimal, strict, depth-bounded zero-dependency JSON parser for glTF 2.0 metadata.

use crate::types::IoError;
use std::collections::HashMap;

const MAX_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(HashMap<String, JsonValue>),
}

impl JsonValue {
    pub(crate) fn as_object(&self) -> Option<&HashMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n >= 0.0 && n <= (usize::MAX as f64) && n.fract() == 0.0 {
            Some(n as usize)
        } else {
            None
        }
    }

    pub(crate) fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n >= 0.0 && n <= f64::from(u32::MAX) && n.fract() == 0.0 {
            Some(n as u32)
        } else {
            None
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }
}

pub(crate) fn parse_json(bytes: &[u8]) -> Result<JsonValue, IoError> {
    let text = std::str::from_utf8(bytes).map_err(|_| IoError::InvalidUtf8)?;
    let mut parser = Parser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    // Allow trailing NUL/space padding from 4-byte aligned GLB JSON chunks.
    while let Some(&b) = parser.bytes.get(parser.pos) {
        if b == 0 || b.is_ascii_whitespace() {
            parser.pos += 1;
        } else {
            return Err(IoError::InvalidFormat("trailing data after JSON root"));
        }
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, IoError> {
        if depth > MAX_JSON_DEPTH {
            return Err(IoError::LimitExceeded("JSON nesting depth"));
        }
        self.skip_ws();
        let b = self.peek().ok_or(IoError::UnexpectedEof)?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            _ => Err(IoError::InvalidFormat("unexpected JSON token")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], out: JsonValue) -> Result<JsonValue, IoError> {
        let end = self
            .pos
            .checked_add(lit.len())
            .ok_or(IoError::UnexpectedEof)?;
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(out)
        } else {
            Err(IoError::InvalidFormat("invalid JSON literal"))
        }
    }

    fn parse_number(&mut self) -> Result<f64, IoError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = self
            .bytes
            .get(start..self.pos)
            .ok_or(IoError::InvalidFormat("invalid JSON number"))?;
        let s = std::str::from_utf8(slice).map_err(|_| IoError::InvalidUtf8)?;
        let n: f64 = s
            .parse()
            .map_err(|_| IoError::InvalidFormat("failed to parse JSON number"))?;
        if !n.is_finite() {
            return Err(IoError::InvalidFormat("non-finite JSON number"));
        }
        Ok(n)
    }

    fn parse_string(&mut self) -> Result<String, IoError> {
        if self.next() != Some(b'"') {
            return Err(IoError::InvalidFormat("expected opening JSON quote"));
        }
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next().ok_or(IoError::UnexpectedEof)?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos.saturating_add(4))
                                .ok_or(IoError::UnexpectedEof)?;
                            self.pos += 4;
                            let hex_s =
                                std::str::from_utf8(hex).map_err(|_| IoError::InvalidUtf8)?;
                            let code = u32::from_str_radix(hex_s, 16)
                                .map_err(|_| IoError::InvalidFormat("invalid \\uXXXX escape"))?;
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err(IoError::InvalidFormat("invalid JSON escape")),
                    }
                }
                c if c < 0x20 => return Err(IoError::InvalidFormat("control char in JSON string")),
                c if c < 0x80 => out.push(char::from(c)),
                lead => {
                    // Decode one multi-byte UTF-8 character starting at `self.pos - 1`. Only its
                    // own bytes are validated: validating the whole remaining document per
                    // character made string parsing quadratic in the JSON size.
                    let width = match lead {
                        0xC2..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF4 => 4,
                        _ => return Err(IoError::InvalidUtf8),
                    };
                    let start = self.pos - 1;
                    let bytes = self
                        .bytes
                        .get(start..start + width)
                        .ok_or(IoError::UnexpectedEof)?;
                    let s = std::str::from_utf8(bytes).map_err(|_| IoError::InvalidUtf8)?;
                    out.push_str(s);
                    self.pos = start + width;
                }
            }
        }
        Err(IoError::UnexpectedEof)
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, IoError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => return Err(IoError::InvalidFormat("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, IoError> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next() != Some(b':') {
                return Err(IoError::InvalidFormat("expected ':' in JSON object"));
            }
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => return Err(IoError::InvalidFormat("expected ',' or '}' in JSON object")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string_of(json: &[u8]) -> Result<String, IoError> {
        let value = parse_json(json)?;
        value
            .get("s")
            .and_then(JsonValue::as_str)
            .map(str::to_owned)
            .ok_or(IoError::InvalidFormat("missing s"))
    }

    #[test]
    fn decodes_ascii_multibyte_and_escaped_strings() {
        let json = "{\"s\":\"caf\u{e9}_\u{20ac}_\u{1f600}\\u00e7\\n/\"}";
        assert_eq!(
            string_of(json.as_bytes()).ok().as_deref(),
            Some("caf\u{e9}_\u{20ac}_\u{1f600}\u{e7}\n/")
        );
    }

    #[test]
    fn rejects_malformed_utf8_inside_strings() {
        // Lone continuation byte, overlong lead, bad continuation, and a truncated sequence.
        for bad in [
            &b"{\"s\":\"a\x80b\"}"[..],
            &b"{\"s\":\"\xC0\xAF\"}"[..],
            &b"{\"s\":\"\xE2\x28\xA1\"}"[..],
            &b"{\"s\":\"\xF0\x9F"[..],
        ] {
            assert!(string_of(bad).is_err(), "accepted {bad:?}");
        }
        assert!(matches!(
            string_of(b"{\"s\":\"\xE2\x28\xA1\"}"),
            Err(IoError::InvalidUtf8)
        ));
    }

    #[test]
    fn many_strings_parse_in_linear_time() {
        // 40k keys/strings (~1 MiB). The former per-character whole-tail UTF-8 validation made
        // this quadratic (minutes); linear parsing finishes in milliseconds even in debug builds.
        let mut json = String::from("{\"s\":\"x\",\"items\":[");
        for i in 0..20_000 {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!("{{\"name\":\"part_{i:05}_{}\"}}", "caf\u{e9}"));
        }
        json.push_str("]}");
        let started = std::time::Instant::now();
        let value = parse_json(json.as_bytes());
        assert!(value.is_ok());
        let items = value.ok().and_then(|v| {
            v.get("items")
                .and_then(|a| a.as_array().map(<[JsonValue]>::len))
        });
        assert_eq!(items, Some(20_000));
        assert!(
            started.elapsed().as_secs() < 10,
            "JSON parsing is not linear"
        );
    }
}
