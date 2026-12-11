//! Parse and build `application/x-www-form-urlencoded` data: HTML form posts and URL
//! query strings.
//!
//! ```
//! use formcodec::Form;
//!
//! let form = Form::parse("name=Ada+Lovelace&lang=en&lang=fr").unwrap();
//! assert_eq!(form.get("name"), Some("Ada Lovelace"));
//! assert_eq!(form.get_all("lang"), vec!["en", "fr"]);
//! ```
//!
//! Bracketed names such as `user[name]` or `tags[]` can be turned into a tree with
//! [`nested::to_value`].

pub mod error;
pub mod form;
pub mod nested;
pub mod percent;

pub use error::Error;
pub use form::Form;
pub use nested::Value;
