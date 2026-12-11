//! Percent-encoding for one name or value.

use crate::Error;

const HEX: &[u8; 16] = b"0123456789ABCDEF";

fn hex_value(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode urlencoded text: `%XX` is the byte 0xXX and `+` is a space.
pub fn decode(input: &str) -> Result<String, Error> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hi = bytes.get(i + 1).copied().and_then(hex_value);
            let lo = bytes.get(i + 2).copied().and_then(hex_value);
            match (hi, lo) {
                (Some(hi), Some(lo)) => {
                    out.push(hi << 4 | lo);
                    i += 3;
                }
                _ => return Err(Error::BadEscape { offset: i }),
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let text = String::from_utf8(out).map_err(|_| Error::InvalidUtf8)?;
    Ok(text.replace('+', " "))
}

/// Encode one name or value. ASCII letters, digits and `*-._` are kept, a space
/// becomes `+`, and every other byte becomes `%XX` with upper-case hex digits.
pub fn encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'*' | b'-' | b'.' | b'_' => out.push(b as char),
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_escapes_and_spaces() {
        assert_eq!(decode("a+b").unwrap(), "a b");
        assert_eq!(decode("%41%62c").unwrap(), "Abc");
        assert_eq!(decode("K%C3%B6ln").unwrap(), "Köln");
        assert_eq!(decode("100%25").unwrap(), "100%");
        assert_eq!(decode("").unwrap(), "");
    }

    #[test]
    fn lower_case_hex_is_accepted() {
        assert_eq!(decode("%c3%a9").unwrap(), "é");
    }

    #[test]
    fn bad_escapes() {
        assert_eq!(decode("%zz"), Err(Error::BadEscape { offset: 0 }));
        assert_eq!(decode("ab%4"), Err(Error::BadEscape { offset: 2 }));
        assert_eq!(decode("abc%"), Err(Error::BadEscape { offset: 3 }));
    }

    #[test]
    fn invalid_utf8() {
        assert_eq!(decode("%FF%FE"), Err(Error::InvalidUtf8));
    }

    #[test]
    fn encodes_reserved_bytes() {
        assert_eq!(encode("a b&c=d"), "a+b%26c%3Dd");
        assert_eq!(encode("x*y-z._"), "x*y-z._");
        assert_eq!(encode("é"), "%C3%A9");
        assert_eq!(encode("~/?#"), "%7E%2F%3F%23");
    }
}
