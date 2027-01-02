//! What this server's tools answer to a model is written with as few signs as possible: no quotes, no braces, one name a
//! line. It is read back here into what it was, so that it is shown as what it is.
//!
//! The other side is `mcp::formatter::json_to_compact`, on the server.

use serde_json::{Map, Value};

/// The answer, whether it is written so or in JSON. None: it is a text like any other.
pub fn read(text: &str) -> Option<Value> {
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return (value.is_object() || value.is_array()).then_some(value);
    }
    let lines = text.lines().filter(|it| !it.trim().is_empty());
    let lines: Vec<Line> = lines.map(Line::of).collect();
    let first = lines.first()?;
    // A sentence can have a colon too. Its first word is not the name of a field.
    let of_a_thing = |text: &str| field(text).is_some_and(|(name, _)| is_a_name(name));
    let known = first.deep == 0 && of_a_thing(first.said.strip_prefix("- ").unwrap_or(first.said));
    if !known {
        return None;
    }
    let mut at = 0;
    let value = block(&lines, &mut at, 0);
    // What comes after, that is not written so, was added by somebody else.
    (at == lines.len() || at > 2).then_some(value)
}

/// How many were left out of a list, when it says so in the place of the last of them.
pub fn left_out(last: &Value) -> Option<usize> {
    let said = last.as_str()?.strip_prefix("… [")?;
    let (n, rest) = said.split_once(' ')?;
    let n = n.parse().ok()?;
    rest.starts_with("more items elided").then_some(n)
}

/// A long text without what is said, to a model, of where the rest of it is.
pub fn shortened(text: &str) -> &str {
    let at = text.rfind("… [").filter(|_| text.ends_with("lines]"));
    match at {
        Some(at) if text[at..].contains(" chars elided — artefact ") => {
            &text[..at + '…'.len_utf8()]
        }
        _ => text,
    }
}

/// The server keeps the middle of a very long answer for itself, under a name, and says how long all of it is: the start,
/// that name and that size, and the end.
pub fn cut(text: &str) -> Option<(&str, (&str, u64), &str)> {
    const SAYS: &str = "\n...(result spilled: ";
    let at = text.find(SAYS)?;
    let (said, end) = text[at + SAYS.len()..].split_once(")...\n")?;
    let (key, bytes) = said.rsplit_once(", ")?;
    let bytes = bytes.strip_suffix(" bytes")?.parse().ok()?;
    Some((&text[..at], (key, bytes), end))
}

struct Line<'a> {
    deep: usize,
    said: &'a str,
}

impl<'a> Line<'a> {
    fn of(line: &'a str) -> Self {
        let said = line.trim_start_matches(' ');
        Self {
            deep: line.len() - said.len(),
            said,
        }
    }
}

fn is_a_name(name: &str) -> bool {
    let known = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_';
    !name.is_empty() && !name.starts_with(|c: char| c.is_ascii_digit()) && name.chars().all(known)
}

/// `name: what it is`, or `name:` with what it is under it.
fn field(said: &str) -> Option<(&str, &str)> {
    match said.split_once(": ") {
        Some((name, rest)) => Some((name, rest)),
        None => said.strip_suffix(':').map(|name| (name, "")),
    }
}

/// What is written at this depth: things, or the fields of one.
fn block(lines: &[Line], at: &mut usize, deep: usize) -> Value {
    let is_list = |line: &Line| line.deep == deep && line.said.starts_with('-');
    match lines.get(*at) {
        Some(line) if is_list(line) => list(lines, at, deep),
        Some(line) if line.deep == deep => {
            let mut fields = Map::new();
            all_fields(lines, at, deep, &mut fields);
            Value::Object(fields)
        }
        // Nothing was under its name: all that it had was empty.
        _ => Value::Object(Map::new()),
    }
}

fn list(lines: &[Line], at: &mut usize, deep: usize) -> Value {
    let mut all = Vec::new();
    while let Some(line) = lines.get(*at).filter(|it| it.deep == deep) {
        let Some(said) = line.said.strip_prefix('-') else {
            break;
        };
        let said = said.trim_start();
        *at += 1;
        let named = field(said).filter(|(name, _)| !name.contains([' ', '"', '[']));
        let Some((name, rest)) = named else {
            all.push(match said {
                "" => Value::Object(Map::new()),
                said => scalar(said),
            });
            continue;
        };
        // Its first field is on the line of its mark, the others are under it.
        let mut fields = Map::new();
        let first = value(rest, lines, at, deep + 2);
        fields.insert(name.to_string(), first);
        all_fields(lines, at, deep + 2, &mut fields);
        all.push(Value::Object(fields));
    }
    Value::Array(all)
}

fn all_fields(lines: &[Line], at: &mut usize, deep: usize, fields: &mut Map<String, Value>) {
    while let Some(line) = lines.get(*at).filter(|it| it.deep == deep) {
        let Some((name, rest)) = field(line.said).filter(|_| !line.said.starts_with("- ")) else {
            break;
        };
        *at += 1;
        let it = value(rest, lines, at, deep);
        fields.insert(name.to_string(), it);
    }
}

/// What a name has: on its line, or under it.
fn value(rest: &str, lines: &[Line], at: &mut usize, deep: usize) -> Value {
    match rest {
        "" => block(lines, at, deep + 2),
        rest => scalar(rest),
    }
}

fn scalar(said: &str) -> Value {
    match said {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "null" => return Value::Null,
        "{}" => return Value::Object(Map::new()),
        "[]" => return Value::Array(Vec::new()),
        _ => {}
    }
    if said.starts_with('"') {
        // Its quotes are those of JSON.
        if let Ok(said) = serde_json::from_str::<String>(said) {
            return Value::String(said);
        }
    }
    if let Some(inside) = said.strip_prefix('[').and_then(|it| it.strip_suffix(']')) {
        return Value::Array(between(inside).into_iter().map(scalar).collect());
    }
    match serde_json::from_str::<serde_json::Number>(said) {
        // The same number is written the same way: `007` and `1e3` are texts.
        Ok(n) if n.to_string() == said => Value::Number(n),
        _ => Value::String(said.to_string()),
    }
}

/// The parts of a list on one line. A comma between quotes is not one.
fn between(said: &str) -> Vec<&str> {
    let (mut all, mut from) = (Vec::new(), 0);
    let (mut quoted, mut escaped) = (false, false);
    for (at, c) in said.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' if quoted || at == from => quoted = !quoted,
            ',' if !quoted && said[at..].starts_with(", ") => {
                all.push(&said[from..at]);
                from = at + 2;
            }
            _ => {}
        }
    }
    all.push(&said[from..]);
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_list_of_things_is_read_back() {
        let said = "has_more: false\nitems:\n  - created_at: 2026-12-26T00:34:33.879281968+00:00\n    file_count: 0\n    \
                    name: voisin\n    tags: [a, \"b, c\", d]\n  - name: Fix: the bug\n    description: \"a\\n\\\"b\\\"\"\n    \
                    owner:\n      name: moi\n    steps:\n      - id: 1\n        done: true\n      - id: 2\nlimit: 50";
        assert_eq!(
            read(said).unwrap(),
            json!({"has_more": false, "items": [
                {"created_at": "2026-12-26T00:34:33.879281968+00:00", "file_count": 0, "name": "voisin", "tags": ["a", "b, c", "d"]},
                {"name": "Fix: the bug", "description": "a\n\"b\"", "owner": {"name": "moi"}, "steps": [{"id": 1, "done": true}, {"id": 2}]},
            ], "limit": 50})
        );
        assert_eq!(
            read("- id: a\n  n: 1\n- id: b").unwrap(),
            json!([{"id": "a", "n": 1}, {"id": "b"}])
        );
    }

    #[test]
    fn what_is_left_empty_and_what_is_shortened_are_read_too() {
        let said = "plan:\n  id: x\n  meta:\ntasks:\n  - \n  - id: 1\n  - … [12 more items elided — artefact ab, 90 lines]\n_budget:\n  bytes: 9000";
        let read = read(said).unwrap();
        assert_eq!(read["plan"], json!({"id": "x", "meta": {}}));
        assert_eq!(read["tasks"].as_array().unwrap().len(), 3);
        assert_eq!(left_out(&read["tasks"][2]), Some(12));
        assert_eq!(left_out(&read["tasks"][1]), None);
        assert_eq!(read["_budget"]["bytes"], 9000);
        assert_eq!(
            shortened("Un texte… [40 chars elided — artefact ab, 90 lines]"),
            "Un texte…"
        );
        assert_eq!(shortened("… [lines]"), "… [lines]");
    }

    #[test]
    fn the_middle_that_is_not_there_is_not_read_as_a_line() {
        let said =
            "a\nb\n...(result spilled: df7d2219-7491-4764-a550-d3e903bd9801, 20596 bytes)...\nc\nd";
        let it = ("df7d2219-7491-4764-a550-d3e903bd9801", 20_596);
        assert_eq!(cut(said), Some(("a\nb", it, "c\nd")));
        assert_eq!(cut("a\n...(result spilled: x)...\nb"), None);
        assert_eq!(cut("a"), None);
    }

    #[test]
    fn a_sentence_stays_a_sentence() {
        for said in [
            "",
            "Le plan est créé.",
            "Error: not found",
            "Note: this was done\nid: x",
            "3",
            "fn main() {}",
            "deleted",
        ] {
            assert_eq!(read(said), None, "{said}");
        }
        assert_eq!(read("{\"a\": 1}"), Some(json!({"a": 1})));
        assert_eq!(read("deleted: true"), Some(json!({"deleted": true})));
        // What an engine adds at the end hides nothing of what comes before.
        let cut = read("id: x\ntitle: Un\nstatus: draft\n[output truncated]").unwrap();
        assert_eq!(cut["status"], "draft");
    }
}
