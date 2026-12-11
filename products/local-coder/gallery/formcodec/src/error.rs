use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A `%` that is not followed by two hex digits. `offset` is the byte offset of the
    /// `%` in the text that was being parsed.
    BadEscape { offset: usize },
    /// The decoded bytes are not valid UTF-8.
    InvalidUtf8,
    /// A bracketed name such as `user[name` is missing its closing bracket, or has text
    /// after one (`user[name]x`).
    BadBracket { name: String },
    /// One name is used both for a single value and for a group, as in `a=1&a[b]=2`.
    Conflict { name: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadEscape { offset } => write!(f, "invalid percent escape at byte {offset}"),
            Error::InvalidUtf8 => write!(f, "decoded text is not valid UTF-8"),
            Error::BadBracket { name } => write!(f, "malformed brackets in name {name:?}"),
            Error::Conflict { name } => write!(f, "{name:?} is used for both a value and a group"),
        }
    }
}

impl std::error::Error for Error {}
