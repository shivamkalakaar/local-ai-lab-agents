//! Bracketed names, as used by Rails, PHP and many form libraries:
//!
//! ```text
//! user[name]=Ada&user[langs][]=en&user[langs][]=fr
//! ```
//!
//! becomes `{"user": {"langs": ["en", "fr"], "name": "Ada"}}`.

use std::collections::BTreeMap;

use crate::{Error, Form};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Text(String),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }

    /// The child called `key`, if this is a map.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Map(map) => map.get(key),
            _ => None,
        }
    }

    /// The item at `index`, if this is a list.
    pub fn at(&self, index: usize) -> Option<&Value> {
        match self {
            Value::List(items) => items.get(index),
            _ => None,
        }
    }

    /// Follow a path of map keys, e.g. `value.path(&["user", "name"])`.
    pub fn path(&self, keys: &[&str]) -> Option<&Value> {
        keys.iter().try_fold(self, |node, key| node.get(key))
    }
}

/// Split a name into its parts: `a[b][]` becomes `["a", "b", ""]`.
pub fn split_name(name: &str) -> Result<Vec<&str>, Error> {
    let bad = || Error::BadBracket { name: name.to_string() };
    let Some(open) = name.find('[') else {
        return Ok(vec![name]);
    };
    if open == 0 {
        return Err(bad());
    }
    let mut parts = vec![&name[..open]];
    let mut rest = &name[open..];
    while !rest.is_empty() {
        if !rest.starts_with('[') {
            return Err(bad());
        }
        let close = rest.find(']').ok_or_else(bad)?;
        parts.push(&rest[1..close]);
        rest = &rest[close + 1..];
    }
    Ok(parts)
}

/// Build a tree from a form's bracketed names. A plain name that repeats keeps its
/// last value; use `[]` to collect several values into a list.
pub fn to_value(form: &Form) -> Result<Value, Error> {
    let mut root = Value::Map(BTreeMap::new());
    for (name, value) in form.iter() {
        let parts = split_name(name)?;
        insert(&mut root, &parts, value, name, 0)?;
    }
    Ok(root)
}

fn empty_for(next: &str) -> Value {
    if next.is_empty() {
        Value::List(Vec::new())
    } else {
        Value::Map(BTreeMap::new())
    }
}

fn insert(node: &mut Value, parts: &[&str], value: &str, name: &str, depth: usize) -> Result<(), Error> {
    let conflict = || Error::Conflict { name: name.to_string() };
    let (first, rest) = parts.split_first().expect("names have at least one part");
    match node {
        Value::Map(map) => {
            if first.is_empty() && depth > 0 {
                return Err(conflict());
            }
            if rest.is_empty() {
                if matches!(map.get(*first), Some(Value::Map(_) | Value::List(_))) {
                    return Err(conflict());
                }
                map.insert(first.to_string(), Value::Text(value.to_string()));
                return Ok(());
            }
            let child = map.entry(first.to_string()).or_insert_with(|| empty_for(rest[0]));
            insert(child, rest, value, name, depth + 1)
        }
        Value::List(items) => {
            if !first.is_empty() {
                return Err(conflict());
            }
            if rest.is_empty() {
                items.push(Value::Text(value.to_string()));
                return Ok(());
            }
            let mut child = empty_for(rest[0]);
            insert(&mut child, rest, value, name, depth + 1)?;
            items.push(child);
            Ok(())
        }
        Value::Text(_) => Err(conflict()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_names() {
        assert_eq!(split_name("plain").unwrap(), vec!["plain"]);
        assert_eq!(split_name("a[b][]").unwrap(), vec!["a", "b", ""]);
        assert_eq!(split_name("a[b c]").unwrap(), vec!["a", "b c"]);
    }

    #[test]
    fn rejects_bad_brackets() {
        for name in ["a[b", "a[b]c", "[a]", "a]["] {
            assert!(split_name(name).is_err(), "{name}");
        }
    }
}
