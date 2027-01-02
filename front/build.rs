//! The names of the texts and what goes in each, from the English ones, so that `tr!("…")` is checked when the screens are
//! compiled.
use std::fmt::Write;

fn main() {
    println!("cargo:rerun-if-changed=texts/en.json");
    let texts = std::fs::read_to_string("texts/en.json").expect("texts/en.json");
    let texts: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&texts).expect("texts/en.json is a flat object");
    let mut names: Vec<_> = texts.iter().collect();
    names.sort_unstable_by_key(|(name, _)| *name);
    let mut out = String::from("pub const NAMES: &[(&str, &[&str])] = &[\n");
    for (name, text) in names {
        let text = text.as_str().expect("a text");
        let holes = text.split('{').skip(1).filter_map(|it| it.split_once('}'));
        let holes: Vec<&str> = holes.map(|(hole, _)| hole).collect();
        writeln!(out, "    ({name:?}, &{holes:?}),").unwrap();
    }
    out.push_str("];\n");
    let to = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("names.rs");
    std::fs::write(to, out).unwrap();
}
