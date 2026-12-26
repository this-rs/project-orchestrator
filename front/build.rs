//! The names of the texts, from the English ones, so that `tr!("…")` is checked when the screens are compiled.
use std::fmt::Write;

fn main() {
    println!("cargo:rerun-if-changed=texts/en.json");
    let texts = std::fs::read_to_string("texts/en.json").expect("texts/en.json");
    let texts: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&texts).expect("texts/en.json is a flat object");
    let mut names: Vec<&String> = texts.keys().collect();
    names.sort_unstable();
    let mut out = String::from("pub const NAMES: &[&str] = &[\n");
    for name in names {
        writeln!(out, "    {name:?},").unwrap();
    }
    out.push_str("];\n");
    let to = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("names.rs");
    std::fs::write(to, out).unwrap();
}
