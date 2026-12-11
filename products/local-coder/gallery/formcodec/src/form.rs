use std::fmt;
use std::str::FromStr;

use crate::percent;
use crate::Error;

/// An ordered list of name/value pairs. A name may appear more than once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Form {
    pairs: Vec<(String, String)>,
}

impl Form {
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse urlencoded text such as a query string or a form body.
    ///
    /// A leading `?` is ignored. Pairs are separated by `&` or `;`, and empty pairs are
    /// skipped. A pair without `=` is a name with an empty value. On a bad escape the
    /// error's offset is the byte offset of the `%` in `input` (after any `?`).
    pub fn parse(input: &str) -> Result<Form, Error> {
        let body = input.strip_prefix('?').unwrap_or(input);
        let decoded = percent::decode(body)?;
        let mut form = Form::new();
        for pair in decoded.split(['&', ';']) {
            if pair.is_empty() {
                continue;
            }
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            form.append(name, value);
        }
        Ok(form)
    }

    pub fn append(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.pairs.push((name.into(), value.into()));
    }

    /// Replace every value for `name` with a single `value`, keeping the position of the
    /// first existing pair (or appending if there is none).
    pub fn set(&mut self, name: &str, value: impl Into<String>) {
        let value = value.into();
        match self.pairs.iter().position(|(n, _)| n == name) {
            Some(first) => {
                self.pairs[first].1 = value;
                let mut index = 0;
                self.pairs.retain(|(n, _)| {
                    let keep = index <= first || n != name;
                    index += 1;
                    keep
                });
            }
            None => self.append(name, value),
        }
    }

    /// The first value for `name`.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.pairs.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// Every value for `name`, in order.
    pub fn get_all(&self, name: &str) -> Vec<&str> {
        self.pairs.iter().filter(|(n, _)| n == name).map(|(_, v)| v.as_str()).collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.pairs.iter().any(|(n, _)| n == name)
    }

    /// Remove every pair called `name` and return how many were removed.
    pub fn remove(&mut self, name: &str) -> usize {
        let before = self.pairs.len();
        self.pairs.retain(|(n, _)| n != name);
        before - self.pairs.len()
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.pairs.iter().map(|(n, v)| (n.as_str(), v.as_str()))
    }

    /// Sort pairs by name, keeping the order of values that share a name.
    pub fn sort(&mut self) {
        self.pairs.sort_by(|a, b| a.0.cmp(&b.0));
    }
}

impl fmt::Display for Form {
    /// Serialise as urlencoded text, e.g. `q=rock+music&page=2`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (name, value)) in self.pairs.iter().enumerate() {
            if i > 0 {
                f.write_str("&")?;
            }
            write!(f, "{}={}", percent::encode(name), percent::encode(value))?;
        }
        Ok(())
    }
}

impl FromStr for Form {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Form::parse(s)
    }
}

impl<N: Into<String>, V: Into<String>> FromIterator<(N, V)> for Form {
    fn from_iter<I: IntoIterator<Item = (N, V)>>(iter: I) -> Self {
        let mut form = Form::new();
        for (name, value) in iter {
            form.append(name, value);
        }
        form
    }
}
