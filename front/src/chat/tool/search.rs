//! What a search looked for, and where it is: by file, by folder, with the words that were found.

use leptos::prelude::*;
use serde_json::Value;
use wasm_bindgen::JsCast;

use super::files::{file_head, some_lines};
use super::{answered, first, middle, more_lines, said};
use crate::talk::transcript::Went;
use crate::talk::{code, compact};
use crate::{tr, trn};

/// So many lines are drawn, so many files are named.
const MOST: usize = 100;

pub fn gist(input: &Value) -> String {
    let place = [
        said(input, "path"),
        said(input, "glob"),
        said(input, "type"),
    ];
    let place = place.into_iter().find(|it| !it.is_empty());
    let pattern = said(input, "pattern");
    match place {
        Some(place) => format!("{pattern} — {place}"),
        None => pattern.to_string(),
    }
}

/// Where it looked, and through what.
fn asked(input: &Value, found: Option<String>) -> AnyView {
    let of = |name: &str| Some(said(input, name).to_string()).filter(|it| !it.is_empty());
    let path = of("path").map(|path| tr!("siteChat.search.inPath", path = path));
    let glob = of("glob").map(|glob| tr!("siteChat.search.globFilter", glob = glob));
    let kind = of("type").map(|kind| tr!("siteChat.search.typeFilter", type = kind));
    let through = [path, glob, kind].into_iter().flatten();
    let through = through
        .map(|it| view! { <span class="po-tag-s">{it}</span> })
        .collect_view();
    view! {
        <p class="po-asked"><code dir="ltr">{said(input, "pattern").to_string()}</code>{through}{found.map(|it| view! { <small>{it}</small> })}</p>
    }
    .into_any()
}

/// `src/a.rs:12:let x`, or `src/a.rs-13-let y` for a line that is only around.
fn at_a_line(line: &str) -> Option<(&str, u64, &str)> {
    for mark in [':', '-'] {
        // A path can have the mark in it: the number that follows says which one is the right one.
        for (at, _) in line.match_indices(mark) {
            let rest = &line[at + 1..];
            let Some((number, text)) = rest.split_once(mark) else {
                break;
            };
            if let (Ok(number), true) = (number.parse(), at > 0) {
                return Some((&line[..at], number, text));
            }
        }
    }
    None
}

/// The lines that were found, file by file, in the order that they came in; and what is not one.
#[derive(Debug, Default, PartialEq)]
struct Found<'a> {
    files: Vec<(&'a str, Vec<(u64, &'a str)>)>,
    other: Vec<&'a str>,
}

fn by_file<'a>(result: &'a str, only: &'a str) -> Found<'a> {
    let mut all = Found::default();
    for line in result.lines().filter(|it| !it.is_empty() && *it != "--") {
        // In one file, its name is not said again.
        let alone = || {
            let (number, text) = line.split_once(':')?;
            (!only.is_empty()).then_some((only, number.parse().ok()?, text))
        };
        match at_a_line(line).or_else(alone) {
            Some((path, number, text)) => match all.files.last_mut() {
                Some((known, lines)) if *known == path => lines.push((number, text)),
                _ => all.files.push((path, vec![(number, text)])),
            },
            None => all.other.push(line),
        }
    }
    all
}

/// `src/a.rs:12`: how many there are in each.
fn counted(result: &str) -> Vec<(&str, u64)> {
    let all = result.lines().filter_map(|line| {
        let (path, many) = line.rsplit_once(':')?;
        Some((path, many.trim().parse().ok()?))
    });
    all.collect()
}

/// The words that were found, in what is already coloured. What cannot be read as a pattern marks nothing.
struct Marks(Option<js_sys::RegExp>);

impl Marks {
    fn of(input: &Value) -> Self {
        let pattern = said(input, "pattern");
        let any_case = input.get("-i").and_then(Value::as_bool) == Some(true);
        let flags = if any_case { "giu" } else { "gu" };
        let with = js_sys::Array::of2(&pattern.into(), &flags.into());
        // One that the browser does not read throws: it is asked so that it can be said no to.
        let made = js_sys::Reflect::get(&js_sys::global(), &"RegExp".into());
        let made = made.and_then(|it| it.dyn_into::<js_sys::Function>());
        let made = made.and_then(|it| js_sys::Reflect::construct(&it, &with));
        let made = made.ok().and_then(|it| it.dyn_into().ok());
        Self(made.filter(|_| !pattern.is_empty()))
    }

    /// Where they are, in bytes.
    fn found(&self, text: &str) -> Vec<(usize, usize)> {
        let Some(pattern) = &self.0 else {
            return Vec::new();
        };
        let mut all = Vec::new();
        pattern.set_last_index(0);
        // One line does not hold a page: past so many, the others are not marked.
        while let Some(found) = pattern.exec(text).filter(|_| all.len() < 50) {
            let word = found.get(0).as_string().unwrap_or_default();
            if word.is_empty() {
                pattern.set_last_index(pattern.last_index() + 1);
                continue;
            }
            let end = pattern.last_index() as usize;
            let start = end - word.encode_utf16().count();
            if let (Some(from), Some(to)) = (byte_at(text, start), byte_at(text, end)) {
                all.push((from, to));
            }
        }
        all
    }
}

/// The browser counts in UTF-16.
fn byte_at(text: &str, units: usize) -> Option<usize> {
    let mut seen = 0;
    for (at, it) in text.char_indices() {
        if seen >= units {
            return Some(at);
        }
        seen += it.len_utf16();
    }
    (seen >= units).then_some(text.len())
}

/// The line, with what was found under a mark: the colours are only around it.
fn marked(language: &str, text: &str, all: &[(usize, usize)]) -> String {
    let mut html = String::new();
    let mut from = 0;
    for (start, end) in all {
        html.push_str(&code::html(language, &text[from..*start]));
        html.push_str("<mark>");
        html.push_str(&code::html("", &text[*start..*end]));
        html.push_str("</mark>");
        from = *end;
    }
    html.push_str(&code::html(language, &text[from..]));
    html
}

pub fn lines(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let Some(result) = result.filter(|_| went == Went::Well) else {
        return view! { {asked(input, None)}{answered(result, went)} }.into_any();
    };
    match said(input, "output_mode") {
        "count" => {
            let all = counted(result);
            if !all.is_empty() {
                return many(input, &all);
            }
        }
        "" | "files_with_matches" => return files(input, Some(result), went),
        _ => {}
    }
    // The end begins in the middle of a line, that is not one.
    let cut = compact::cut(result);
    let (start, end) = match cut {
        Some((start, _, end)) => (start, end.split_once('\n').map_or("", |it| it.1)),
        None => (result, ""),
    };
    let mut found = by_file(start, said(input, "path"));
    let last = by_file(end, said(input, "path"));
    found.files.extend(last.files);
    found.other.extend(last.other);
    let many: usize = found.files.iter().map(|it| it.1.len()).sum();
    if many == 0 {
        return files(input, Some(result), went);
    }
    let says = trn!(
        "siteChat.search.results.one",
        "siteChat.search.results.other",
        many
    );
    let marks = Marks::of(input);
    let mut left = MOST;
    let mut drawn = Vec::new();
    for (path, lines) in &found.files {
        if left == 0 {
            break;
        }
        let (shown, _) = first(lines, left);
        left -= shown.len();
        let html = some_lines(path, shown, |language, text| {
            marked(language, text, &marks.found(text))
        });
        drawn.push(view! { {file_head(path)}<div inner_html=html></div> });
    }
    let other = found.other.join("\n");
    view! {
        {asked(input, Some(says))}
        {drawn}
        {more_lines(many.saturating_sub(MOST))}
        {cut.map(|it| view! { <p class="po-tool-more">{middle(it.1)}</p> })}
        {(!other.is_empty()).then(|| view! { <p class="po-tool-more">{other}</p> })}
    }
    .into_any()
}

fn many(input: &Value, all: &[(&str, u64)]) -> AnyView {
    let says = trn!(
        "siteChat.search.files.one",
        "siteChat.search.files.other",
        all.len()
    );
    let (shown, more) = first(all, MOST);
    let one = |(path, many): &(&str, u64)| view! { <li><b>{*many}</b><span>{path.to_string()}</span></li> };
    view! {
        {asked(input, Some(says))}
        <ul class="po-paths po-paths--many" dir="ltr">{shown.iter().map(one).collect_view()}</ul>
        {more_files(more)}
    }
    .into_any()
}

fn more_files(n: usize) -> Option<impl IntoView> {
    (n > 0).then(|| {
        let says = trn!(
            "siteChat.search.moreFiles.one",
            "siteChat.search.moreFiles.other",
            n
        );
        view! { <p class="po-tool-more">{says}</p> }
    })
}

/// The files of each folder, in the order that they came in.
fn by_folder<'a>(all: &[&'a str]) -> Vec<(&'a str, Vec<&'a str>)> {
    let mut folders: Vec<(&str, Vec<&str>)> = Vec::new();
    for path in all {
        let (folder, name) = path.rsplit_once('/').unwrap_or(("", path));
        match folders.iter_mut().find(|it| it.0 == folder) {
            Some((_, names)) => names.push(name),
            None => folders.push((folder, vec![name])),
        }
    }
    folders
}

pub fn files(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let Some(result) = result.filter(|_| went == Went::Well) else {
        return view! { {asked(input, None)}{answered(result, went)} }.into_any();
    };
    let all: Vec<&str> = result
        .lines()
        .map(str::trim)
        .filter(|it| !it.is_empty())
        .collect();
    // `Found 3 files`, and `No files found`, are said by the engine: they are no names.
    let is_name =
        |it: &&str| it.contains(['/', '.']) && !it.contains(": ") && !it.starts_with("No ");
    let names: Vec<&str> = all.iter().copied().filter(is_name).collect();
    if names.is_empty() {
        let says = tr!("siteChat.search.noMatches");
        return view! { {asked(input, None)}<p class="po-tool-wait">{says}</p> }.into_any();
    }
    let says = trn!(
        "siteChat.search.files.one",
        "siteChat.search.files.other",
        names.len()
    );
    let (shown, more) = first(&names, MOST);
    let folder = |(folder, names): (&str, Vec<&str>)| {
        let names = names
            .into_iter()
            .map(|it| view! { <li><span>{it.to_string()}</span></li> });
        view! {
            {(!folder.is_empty()).then(|| view! { <p class="po-file" dir="ltr"><span>{format!("{folder}/")}</span></p> })}
            <ul class="po-paths" dir="ltr">{names.collect_view()}</ul>
        }
    };
    view! {
        {asked(input, Some(says))}
        {by_folder(shown).into_iter().map(folder).collect_view()}
        {more_files(more)}
    }
    .into_any()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_says_where_it_is() {
        assert_eq!(
            at_a_line("src/a.rs:12:let x: u8"),
            Some(("src/a.rs", 12, "let x: u8"))
        );
        assert_eq!(at_a_line("a-b/c-d.rs-13-}"), Some(("a-b/c-d.rs", 13, "}")));
        assert_eq!(at_a_line("src/a.rs"), None);
        assert_eq!(at_a_line("un: deux"), None);
        let found = by_file("a.rs:1:x\na.rs-2-y\n--\nb.rs:3:z\nfin", "");
        assert_eq!(
            found.files,
            [("a.rs", vec![(1, "x"), (2, "y")]), ("b.rs", vec![(3, "z")])]
        );
        assert_eq!(found.other, ["fin"]);
        assert_eq!(by_file("12:x", "a.rs").files, [("a.rs", vec![(12, "x")])]);
        assert_eq!(counted("a.rs:3\nb/c.rs:12"), [("a.rs", 3), ("b/c.rs", 12)]);
    }

    #[test]
    fn what_is_found_is_marked_and_nothing_is_lost() {
        assert_eq!(
            marked("", "a <b> c", &[(2, 5)]),
            "a <mark>&lt;b&gt;</mark> c"
        );
        assert_eq!(marked("", "abc", &[]), "abc");
        // `é` is one for the browser, and two here; the drawing is two, and four.
        assert_eq!(byte_at("é🙂x", 1), Some(2));
        assert_eq!(byte_at("é🙂x", 3), Some(6));
        assert_eq!(byte_at("é", 2), None);
        assert_eq!(
            by_folder(&["a/b.rs", "c.rs", "a/d.rs"]),
            [("a", vec!["b.rs", "d.rs"]), ("", vec!["c.rs"])]
        );
    }
}
