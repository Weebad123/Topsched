//! Determinism: the same inputs give the same outputs, to the byte,
//! however often and on however many threads.
//!
//! * [`canonical_json`] writes a value as JSON with the keys of every
//!   object in order, so that two values that are equal are the same
//!   bytes whatever order a map handed its entries out in.
//! * [`assert_deterministic`] runs a function several times and
//!   compares what it returns, as canonical JSON.
//! * [`assert_thread_independent`] runs it on one, two and eight
//!   threads at once and compares.
//!
//! When two runs differ, the failure names the first place they do:
//! the JSON path, and the value each run has there.
//!
//! ```
//! use topsched_testkit::invariants::{assert_deterministic, canonical_json};
//!
//! assert_eq!(
//!     canonical_json(&std::collections::HashMap::from([("b", 2), ("a", 1)])),
//!     r#"{"a":1,"b":2}"#
//! );
//! assert_deterministic(3, || (1..=4).map(|n| n * n).collect::<Vec<u32>>());
//! ```

use serde::Serialize;
use serde_json::Value;

/// `value` as canonical JSON: compact, with the keys of every object
/// sorted.
///
/// # Panics
///
/// If `value` cannot be written as JSON: a map whose keys are not
/// strings or numbers, a number that is not finite.
#[must_use]
#[track_caller]
pub fn canonical_json<T: Serialize + ?Sized>(value: &T) -> String {
    let value = serde_json::to_value(value)
        .unwrap_or_else(|error| panic!("the value cannot be written as JSON: {error}"));
    let mut out = String::new();
    write_canonical(&value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(entries) => {
            // Sorted here, whatever order the map keeps them in.
            let mut keys: Vec<&String> = entries.keys().collect();
            keys.sort_unstable();
            out.push('{');
            for (index, key) in keys.into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(&entries[key], out);
            }
            out.push('}');
        }
        // Scalars are written one way only.
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// The first place two values differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    /// The JSON path of the place: `$` for the whole value, `$.a[3].b`
    /// for a value inside it.
    pub path: String,
    /// What the first value has there, as canonical JSON; `nothing` if
    /// it has nothing there.
    pub left: String,
    /// What the second has.
    pub right: String,
}

impl std::fmt::Display for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let short = |text: &str| -> String {
            if text.chars().count() > 200 {
                let head: String = text.chars().take(199).collect();
                format!("{head}…")
            } else {
                text.to_owned()
            }
        };
        write!(
            f,
            "at {}: {} in one run, {} in another",
            self.path,
            short(&self.left),
            short(&self.right)
        )
    }
}

/// The first place `left` and `right` differ, walking objects in key
/// order and arrays from the start; `None` if they are equal.
#[must_use]
pub fn first_difference(left: &Value, right: &Value) -> Option<Difference> {
    fn canonical(value: Option<&Value>) -> String {
        value.map_or_else(
            || "nothing".to_owned(),
            |value| {
                let mut out = String::new();
                write_canonical(value, &mut out);
                out
            },
        )
    }
    fn walk(path: &str, left: &Value, right: &Value) -> Option<Difference> {
        match (left, right) {
            (Value::Object(a), Value::Object(b)) => {
                let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
                keys.sort_unstable();
                keys.dedup();
                for key in keys {
                    let plain = !key.is_empty()
                        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
                    let at = if plain {
                        format!("{path}.{key}")
                    } else {
                        format!("{path}[{}]", Value::String(key.clone()))
                    };
                    match (a.get(key), b.get(key)) {
                        (Some(x), Some(y)) => {
                            if let Some(found) = walk(&at, x, y) {
                                return Some(found);
                            }
                        }
                        (x, y) => {
                            return Some(Difference {
                                path: at,
                                left: canonical(x),
                                right: canonical(y),
                            })
                        }
                    }
                }
                None
            }
            (Value::Array(a), Value::Array(b)) => {
                for index in 0..a.len().max(b.len()) {
                    let at = format!("{path}[{index}]");
                    match (a.get(index), b.get(index)) {
                        (Some(x), Some(y)) => {
                            if let Some(found) = walk(&at, x, y) {
                                return Some(found);
                            }
                        }
                        (x, y) => {
                            return Some(Difference {
                                path: at,
                                left: canonical(x),
                                right: canonical(y),
                            })
                        }
                    }
                }
                None
            }
            (a, b) if a == b => None,
            (a, b) => Some(Difference {
                path: path.to_owned(),
                left: canonical(Some(a)),
                right: canonical(Some(b)),
            }),
        }
    }
    walk("$", left, right)
}

#[track_caller]
fn to_value<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value)
        .unwrap_or_else(|error| panic!("the value cannot be written as JSON: {error}"))
}

/// Runs `f` `runs` times and compares what it returns with what the
/// first run returned: `Ok` if every run gave the same canonical JSON,
/// or the run that differed, counted from 0, and where.
///
/// # Panics
///
/// If what `f` returns cannot be written as JSON.
#[track_caller]
pub fn check_deterministic<T: Serialize>(
    runs: u32,
    f: impl Fn() -> T,
) -> Result<(), (u32, Difference)> {
    let mut first: Option<(Value, String)> = None;
    for run in 0..runs {
        let value = to_value(&f());
        let mut bytes = String::new();
        write_canonical(&value, &mut bytes);
        match &first {
            None => first = Some((value, bytes)),
            Some((expected, expected_bytes)) => {
                if &bytes != expected_bytes {
                    let difference = first_difference(expected, &value).unwrap_or(Difference {
                        path: "$".to_owned(),
                        left: expected_bytes.clone(),
                        right: bytes,
                    });
                    return Err((run, difference));
                }
            }
        }
    }
    Ok(())
}

/// Runs `f` `runs` times and panics unless every run returns the same
/// thing, compared byte for byte as [`canonical_json`]. The failure
/// names the run that differed from the first, the first JSON path at
/// which it did, and the two values there.
///
/// # Panics
///
/// If two runs differ, or what `f` returns cannot be written as JSON.
#[track_caller]
pub fn assert_deterministic<T: Serialize>(runs: u32, f: impl Fn() -> T) {
    if let Err((run, difference)) = check_deterministic(runs, f) {
        panic!("not deterministic: run {run} differs from run 0 {difference}");
    }
}

/// How many threads [`assert_thread_independent`] runs on at once, in
/// turn.
pub const THREAD_COUNTS: [usize; 3] = [1, 2, 8];

/// Runs `f` on one thread, then on two at once, then on eight at once,
/// and compares what every call returned with what the first returned:
/// `Ok` if all gave the same canonical JSON, or how many threads were
/// running when one differed, and where.
///
/// # Panics
///
/// If `f` panics, or what it returns cannot be written as JSON.
pub fn check_thread_independent<T, F>(f: F) -> Result<(), (usize, Difference)>
where
    T: Serialize + Send,
    F: Fn() -> T + Sync,
{
    let mut first: Option<Value> = None;
    for threads in THREAD_COUNTS {
        let outputs: Vec<Value> = std::thread::scope(|scope| {
            let running: Vec<_> = (0..threads)
                .map(|_| scope.spawn(|| to_value(&f())))
                .collect();
            running
                .into_iter()
                .map(|thread| match thread.join() {
                    Ok(value) => value,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        });
        for value in outputs {
            match &first {
                None => first = Some(value),
                Some(expected) => {
                    if let Some(difference) = first_difference(expected, &value) {
                        return Err((threads, difference));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Runs `f` on one, two and eight threads at once and panics unless
/// every call returns the same thing, compared as [`canonical_json`].
///
/// A function whose result depends on how many threads run it, or on
/// which thread runs first — one that draws from a generator the
/// threads share, counts in a static, or reads the thread's ID — is
/// caught here.
///
/// # Panics
///
/// If two calls differ, `f` panics, or what it returns cannot be
/// written as JSON.
#[track_caller]
pub fn assert_thread_independent<T, F>(f: F)
where
    T: Serialize + Send,
    F: Fn() -> T + Sync,
{
    if let Err((threads, difference)) = check_thread_independent(f) {
        panic!(
            "not thread independent: with {threads} thread(s) running, a call differs {difference}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn canonical_json_sorts_keys_at_every_depth_and_is_compact() {
        let mut inner = HashMap::new();
        for key in ["zeta", "alpha", "mid", "Beta", "10", "9"] {
            inner.insert(key, key.len());
        }
        let value = BTreeMap::from([("outer", vec![inner.clone(), inner])]);
        assert_eq!(
            canonical_json(&value),
            r#"{"outer":[{"10":2,"9":1,"Beta":4,"alpha":5,"mid":3,"zeta":4},{"10":2,"9":1,"Beta":4,"alpha":5,"mid":3,"zeta":4}]}"#
        );
        // Scalars, escapes and nesting as JSON has them.
        assert_eq!(
            canonical_json(&(1_u8, -2_i64, 1.5_f64, "a\"b\n", true, ())),
            r#"[1,-2,1.5,"a\"b\n",true,null]"#
        );
        assert_eq!(canonical_json(&Option::<u8>::None), "null");
        assert_eq!(canonical_json(&u64::MAX), "18446744073709551615");
        assert_eq!(canonical_json(&Vec::<u8>::new()), "[]");
        assert_eq!(canonical_json(&BTreeMap::<String, u8>::new()), "{}");
        // Keys that need escaping are escaped, and sort as they are.
        assert_eq!(
            canonical_json(&HashMap::from([("a\"", 1), ("a", 2)])),
            r#"{"a":2,"a\"":1}"#
        );
        // A map that hands its entries out in another order every time
        // is the same bytes every time.
        let texts: std::collections::BTreeSet<String> = (0..50)
            .map(|_| {
                let map: HashMap<u32, u32> = (0..100).map(|n| (n, n * n)).collect();
                canonical_json(&map)
            })
            .collect();
        assert_eq!(texts.len(), 1);
    }

    #[test]
    fn what_cannot_be_json_is_a_panic_that_says_so() {
        let failed = std::panic::catch_unwind(|| canonical_json(&f64::NAN)).unwrap();
        // serde_json writes a number that is not finite as null.
        assert_eq!(failed, "null");
        let keyed = std::panic::catch_unwind(|| canonical_json(&HashMap::from([((1, 2), 3)])));
        let said = keyed.unwrap_err();
        let said = said.downcast_ref::<String>().unwrap();
        assert!(said.contains("cannot be written as JSON"), "{said}");
    }

    #[test]
    fn the_first_difference_is_named_by_its_path() {
        let json = |text: &str| -> Value { serde_json::from_str(text).unwrap() };
        let cases = [
            (r#"{"a":1}"#, r#"{"a":1}"#, None),
            (r#"1"#, r#"2"#, Some(("$", "1", "2"))),
            (
                r#"{"a":{"b":[1,2,3]}}"#,
                r#"{"a":{"b":[1,9,3]}}"#,
                Some(("$.a.b[1]", "2", "9")),
            ),
            (
                r#"{"a":[1]}"#,
                r#"{"a":[1,2]}"#,
                Some(("$.a[1]", "nothing", "2")),
            ),
            (
                r#"{"a":1,"b":2}"#,
                r#"{"a":1}"#,
                Some(("$.b", "2", "nothing")),
            ),
            (
                r#"{"z":1,"a":{"x":1}}"#,
                r#"{"z":2,"a":{"x":2}}"#,
                Some(("$.a.x", "1", "2")),
            ),
            (
                r#"{"a b":1}"#,
                r#"{"a b":[]}"#,
                Some((r#"$["a b"]"#, "1", "[]")),
            ),
            (
                r#"[{"k":null}]"#,
                r#"[{"k":false}]"#,
                Some(("$[0].k", "null", "false")),
            ),
            (
                r#"{"a":{"y":1,"x":2}}"#,
                r#"{"a":[1]}"#,
                Some(("$.a", r#"{"x":2,"y":1}"#, "[1]")),
            ),
        ];
        for (left, right, expected) in cases {
            let found = first_difference(&json(left), &json(right));
            let expected = expected.map(|(path, left, right)| Difference {
                path: path.to_owned(),
                left: left.to_owned(),
                right: right.to_owned(),
            });
            assert_eq!(found, expected, "{left} against {right}");
        }
    }

    #[test]
    fn a_function_that_gives_the_same_passes_and_one_that_does_not_is_caught() {
        assert_deterministic(5, || BTreeMap::from([("a", vec![1, 2]), ("b", vec![3])]));
        assert_deterministic(0, || 1);
        assert_deterministic(1, || 1);
        assert_thread_independent(|| (0..100_u64).sum::<u64>());

        // A counter: the second run differs, at one place.
        let calls = AtomicU64::new(0);
        let found = check_deterministic(4, || {
            let call = calls.fetch_add(1, Ordering::SeqCst);
            BTreeMap::from([("fixed", vec![7, 7]), ("moving", vec![1, call.min(2)])])
        });
        let (run, difference) = found.unwrap_err();
        assert_eq!(run, 1);
        assert_eq!(
            difference,
            Difference {
                path: "$.moving[1]".to_owned(),
                left: "0".to_owned(),
                right: "1".to_owned(),
            }
        );
        // The same, as a failure that says so.
        let calls = AtomicU64::new(0);
        let failed = std::panic::catch_unwind(|| {
            assert_deterministic(3, || vec![calls.fetch_add(1, Ordering::SeqCst)]);
        })
        .unwrap_err();
        let said = failed.downcast_ref::<String>().unwrap();
        assert_eq!(
            said,
            "not deterministic: run 1 differs from run 0 at $[0]: 0 in one run, 1 in another"
        );
    }

    #[test]
    fn a_function_that_depends_on_its_thread_is_caught() {
        // What it returns depends on how many calls have been made,
        // by any thread.
        let calls = AtomicU64::new(0);
        let found = check_thread_independent(|| calls.fetch_add(1, Ordering::SeqCst));
        let (threads, difference) = found.unwrap_err();
        assert_eq!(threads, 2);
        assert_eq!(difference.path, "$");
        assert_eq!(difference.left, "0");

        let failed = std::panic::catch_unwind(|| {
            assert_thread_independent(|| format!("{:?}", std::thread::current().id()));
        })
        .unwrap_err();
        let said = failed.downcast_ref::<String>().unwrap();
        assert!(
            said.starts_with("not thread independent: with 2 thread(s) running"),
            "{said}"
        );
    }
}
