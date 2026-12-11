use formcodec::{Error, Form};

#[test]
fn parses_simple_pairs() {
    let form = Form::parse("name=Ada+Lovelace&lang=en").unwrap();
    assert_eq!(form.len(), 2);
    assert_eq!(form.get("name"), Some("Ada Lovelace"));
    assert_eq!(form.get("lang"), Some("en"));
    assert_eq!(form.get("missing"), None);
}

#[test]
fn leading_question_mark_and_semicolons() {
    let form = Form::parse("?page=2;per_page=50").unwrap();
    assert_eq!(form.get("page"), Some("2"));
    assert_eq!(form.get("per_page"), Some("50"));
}

#[test]
fn empty_pairs_names_without_values_and_bare_equals() {
    let form = Form::parse("a=1&&debug&b=&c=x=y&").unwrap();
    let pairs: Vec<_> = form.iter().collect();
    assert_eq!(pairs, vec![("a", "1"), ("debug", ""), ("b", ""), ("c", "x=y")]);
    assert!(Form::parse("").unwrap().is_empty());
}

#[test]
fn repeated_names_keep_their_order() {
    let form = Form::parse("tag=b&tag=a&x=1&tag=c").unwrap();
    assert_eq!(form.get("tag"), Some("b"));
    assert_eq!(form.get_all("tag"), vec!["b", "a", "c"]);
}

#[test]
fn utf8_values() {
    let form = Form::parse("city=K%C3%B6ln&drink=%E2%98%95").unwrap();
    assert_eq!(form.get("city"), Some("Köln"));
    assert_eq!(form.get("drink"), Some("☕"));
}

#[test]
fn invalid_utf8_is_an_error() {
    assert_eq!(Form::parse("x=%FF"), Err(Error::InvalidUtf8));
}

#[test]
fn bad_escape_reports_offset_in_input() {
    assert_eq!(Form::parse("a=1&b=%zz"), Err(Error::BadEscape { offset: 6 }));
    assert_eq!(Form::parse("first=ok;second%4=2"), Err(Error::BadEscape { offset: 15 }));
    assert_eq!(
        Form::parse("q=%G1").unwrap_err().to_string(),
        "invalid percent escape at byte 2"
    );
}

#[test]
fn set_replaces_all_values() {
    let mut form = Form::parse("a=1&b=2&a=3&a=4").unwrap();
    form.set("a", "9");
    assert_eq!(form.to_string(), "a=9&b=2");
    form.set("c", "new");
    assert_eq!(form.to_string(), "a=9&b=2&c=new");
}

#[test]
fn remove_and_contains() {
    let mut form = Form::parse("a=1&b=2&a=3").unwrap();
    assert!(form.contains("a"));
    assert_eq!(form.remove("a"), 2);
    assert!(!form.contains("a"));
    assert_eq!(form.remove("a"), 0);
}

#[test]
fn sort_is_stable() {
    let mut form: Form = [("z", "1"), ("a", "2"), ("z", "0")].into_iter().collect();
    form.sort();
    assert_eq!(form.to_string(), "a=2&z=1&z=0");
}

#[test]
fn serialises_with_escapes() {
    let form: Form = [("q", "rock & roll"), ("sort", "price:asc"), ("note", "50% off")].into_iter().collect();
    assert_eq!(form.to_string(), "q=rock+%26+roll&sort=price%3Aasc&note=50%25+off");
}

#[test]
fn from_str() {
    let form: Form = "x=1".parse().unwrap();
    assert_eq!(form.get("x"), Some("1"));
}

#[test]
fn encoded_separators_stay_inside_names_and_values() {
    let form = Form::parse("q=rock%26roll&filter=size%3DXL&a%26b=1").unwrap();
    let pairs: Vec<_> = form.iter().collect();
    assert_eq!(pairs, vec![("q", "rock&roll"), ("filter", "size=XL"), ("a&b", "1")]);
}

#[test]
fn encoded_plus_is_a_plus() {
    let form = Form::parse("expr=1%2B1&lang=C%2B%2B&tz=UTC+%2B01").unwrap();
    assert_eq!(form.get("expr"), Some("1+1"));
    assert_eq!(form.get("lang"), Some("C++"));
    assert_eq!(form.get("tz"), Some("UTC +01"));
}

#[test]
fn serialise_then_parse_round_trips() {
    let original: Form = [
        ("search", "C++ & Rust"),
        ("filter", "price>=10;rating=5"),
        ("discount", "50%+tax"),
        ("emoji", "naïve ☕"),
        ("a=b", "x&y"),
        ("empty", ""),
    ]
    .into_iter()
    .collect();
    let text = original.to_string();
    assert_eq!(Form::parse(&text).unwrap(), original, "round trip through {text:?}");
}
