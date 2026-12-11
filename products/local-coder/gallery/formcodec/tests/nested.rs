use std::collections::BTreeMap;

use formcodec::nested::to_value;
use formcodec::{Error, Form, Value};

fn tree(input: &str) -> Value {
    to_value(&Form::parse(input).unwrap()).unwrap()
}

fn text(s: &str) -> Value {
    Value::Text(s.to_string())
}

#[test]
fn plain_names_become_a_flat_map() {
    let value = tree("a=1&b=2");
    let expected = Value::Map(BTreeMap::from([("a".to_string(), text("1")), ("b".to_string(), text("2"))]));
    assert_eq!(value, expected);
}

#[test]
fn bracketed_names_nest() {
    let value = tree("user[name]=Ada&user[address][city]=London&user[langs][]=en&user[langs][]=fr");
    assert_eq!(value.path(&["user", "name"]).and_then(Value::as_str), Some("Ada"));
    assert_eq!(value.path(&["user", "address", "city"]).and_then(Value::as_str), Some("London"));
    let langs = value.path(&["user", "langs"]).unwrap();
    assert_eq!(langs, &Value::List(vec![text("en"), text("fr")]));
    assert_eq!(langs.at(1).and_then(Value::as_str), Some("fr"));
}

#[test]
fn encoded_brackets_work_too() {
    let value = tree("user%5Bname%5D=Ada+L&user%5Btags%5D%5B%5D=x");
    assert_eq!(value.path(&["user", "name"]).and_then(Value::as_str), Some("Ada L"));
    assert_eq!(value.path(&["user", "tags"]), Some(&Value::List(vec![text("x")])));
}

#[test]
fn list_of_maps() {
    let value = tree("items[][sku]=A1&items[][sku]=B2");
    let items = value.get("items").unwrap();
    assert_eq!(items.at(0).and_then(|i| i.get("sku")).and_then(Value::as_str), Some("A1"));
    assert_eq!(items.at(1).and_then(|i| i.get("sku")).and_then(Value::as_str), Some("B2"));
}

#[test]
fn repeated_plain_name_keeps_last_value() {
    assert_eq!(tree("a=1&a=2").get("a"), Some(&text("2")));
}

#[test]
fn conflicts_are_errors() {
    for input in ["a=1&a[b]=2", "a[b]=1&a=2", "a[]=1&a[b]=2", "a[b]=1&a[]=2"] {
        let form = Form::parse(input).unwrap();
        assert!(matches!(to_value(&form), Err(Error::Conflict { .. })), "{input}");
    }
}

#[test]
fn malformed_brackets_are_errors() {
    let form = Form::parse("user[name=Ada").unwrap();
    assert_eq!(to_value(&form), Err(Error::BadBracket { name: "user[name".to_string() }));
}
