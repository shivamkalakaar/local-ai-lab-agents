# formcodec

Parse and build `application/x-www-form-urlencoded` data (HTML form posts and URL query strings) in Rust, with no
dependencies.

```rust
use formcodec::Form;

let form = Form::parse("name=Ada+Lovelace&lang=en&lang=fr")?;
form.get("name");          // Some("Ada Lovelace")
form.get_all("lang");      // ["en", "fr"]
form.to_string();          // "name=Ada+Lovelace&lang=en&lang=fr"
```

- `src/percent.rs`: percent-encoding of one name or value
- `src/form.rs`: the `Form` type: parsing, lookup, editing, serialising
- `src/nested.rs`: bracketed names (`user[name]`, `tags[]`) as a tree

Run the tests with `cargo test`.
