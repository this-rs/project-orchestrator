//! The thirteen languages say the same things.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use po_front::texts::LANGUAGES;

type Words = BTreeMap<String, String>;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn words(code: &str) -> Words {
    let at = root().join("texts").join(format!("{code}.json"));
    let text = fs::read_to_string(&at).unwrap_or_else(|error| panic!("{}: {error}", at.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", at.display()))
}

/// What goes in a text: `{n}`, `{name}`.
fn holes(text: &str) -> BTreeSet<&str> {
    let after = text.split('{').skip(1);
    after
        .filter_map(|rest| rest.split_once('}'))
        .map(|(name, _)| name)
        .collect()
}

#[test]
fn every_language_has_every_text_with_the_same_holes() {
    let english = words("en");
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        let theirs = words(language.code);
        for (name, text) in &english {
            match theirs.get(name) {
                None => wrong.push(format!("{}: {name} is missing", language.code)),
                Some(said) if said.trim().is_empty() => {
                    wrong.push(format!("{}: {name} is empty", language.code))
                }
                Some(said) if holes(said) != holes(text) => {
                    wrong.push(format!(
                        "{}: {name} has {:?}, not {:?}",
                        language.code,
                        holes(said),
                        holes(text)
                    ));
                }
                Some(_) => {}
            }
        }
        let more = theirs.keys().filter(|name| !english.contains_key(*name));
        wrong.extend(more.map(|name| format!("{}: {name} is not in English", language.code)));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_language_that_has_texts_can_be_chosen() {
    let files = fs::read_dir(root().join("texts")).unwrap();
    let files: BTreeSet<String> = files
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    let known = LANGUAGES
        .iter()
        .map(|language| format!("{}.json", language.code))
        .collect();
    assert_eq!(files, known);
}

/// The other side of what the compiler checks: a text that no screen says is one that thirteen files carry for nothing.
#[test]
fn every_text_is_said_somewhere() {
    fn read(folder: &Path, all: &mut String) {
        for entry in fs::read_dir(folder).unwrap() {
            let at = entry.unwrap().path();
            if at.is_dir() {
                read(&at, all);
            } else {
                all.push_str(&fs::read_to_string(&at).unwrap());
            }
        }
    }
    let mut code = String::new();
    read(&root().join("src"), &mut code);
    let english = words("en");
    let unsaid: Vec<_> = english
        .keys()
        .filter(|name| !code.contains(&format!("\"{name}\"")))
        .collect();
    assert!(unsaid.is_empty(), "{unsaid:#?}");
}
