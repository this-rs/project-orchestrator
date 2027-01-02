//! A file that is read, written or changed: its name, and its lines with their numbers.

use leptos::prelude::*;
use serde_json::Value;

use super::super::call as named;
use super::super::look::Large;
use super::super::row::short_path;
use super::{Text, answered, first, more_lines};
use crate::talk::code;
use crate::talk::transcript::Went;
use crate::{tr, trn};

/// So many lines are drawn: a file of ten thousand does not hold the page.
const MOST: usize = 400;
/// So many lines around what changes.
const AROUND: usize = 3;

pub fn name(input: &Value) -> String {
    let path = named::path(input).unwrap_or_default();
    path.rsplit('/').next().unwrap_or(path).to_string()
}

/// Which lines of it, when it is not all of them: `:12-40`.
pub fn range(input: &Value) -> String {
    let number = |name: &str| input.get(name).and_then(Value::as_u64);
    let (from, many) = (number("offset"), number("limit"));
    match (from, many) {
        (Some(from), Some(many)) => format!(":{from}-{}", from + many.saturating_sub(1)),
        (Some(from), None) => format!(":{from}+"),
        (None, Some(many)) => format!(":1-{many}"),
        (None, None) => String::new(),
    }
}

/// The name of the file, and what is said of it.
fn head(path: &str, says: impl IntoView) -> impl IntoView {
    let short = short_path(path);
    let (folder, file) = short.rsplit_once('/').unwrap_or(("", &short));
    let folder = match folder {
        "" => String::new(),
        folder => format!("{folder}/"),
    };
    let file = file.to_string();
    view! {
        <p class="po-file" dir="ltr" title=path.to_string()><span>{folder}</span><b>{file}</b>{says}</p>
    }
}

/// What a line is, in a change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    Same,
    Old,
    New,
}

/// A line that is drawn: its number before, its number after.
struct Line<'a> {
    mark: Mark,
    before: Option<u64>,
    after: Option<u64>,
    html: &'a str,
}

/// The lines, in one piece of HTML: there can be hundreds of them in each call, and hundreds of calls. What is written in
/// them was escaped by [`code`].
fn drawn<'a>(lines: impl Iterator<Item = Option<Line<'a>>>, two: bool) -> String {
    let mut html = String::new();
    let mut last = 1;
    for line in lines {
        let Some(line) = line else {
            html.push_str("<div class=\"po-l po-l--gap\">⋯</div>");
            continue;
        };
        last = last
            .max(line.before.unwrap_or(0))
            .max(line.after.unwrap_or(0));
        let (class, sign) = match line.mark {
            Mark::Same => ("po-l", " "),
            Mark::Old => ("po-l po-l--old", "−"),
            Mark::New => ("po-l po-l--new", "+"),
        };
        let number = |n: Option<u64>| n.map(|n| n.to_string()).unwrap_or_default();
        html.push_str(&format!("<div class=\"{class}\">"));
        if two {
            html.push_str(&format!("<u>{}</u>", number(line.before)));
        }
        html.push_str(&format!("<u>{}</u>", number(line.after)));
        if two {
            html.push_str(&format!("<s>{sign}</s>"));
        }
        html.push_str(&format!("<code>{}</code></div>", line.html));
    }
    let digits = last.to_string().len().max(2);
    let two = if two { " po-lines--two" } else { "" };
    format!(
        "<div class=\"po-lines{two}\" style=\"--po-digits:{digits}\" dir=\"ltr\" tabindex=\"0\">{html}</div>"
    )
}

// ============================================================================
// Read
// ============================================================================

/// What a file says, with the number of each line, when whoever reads it wrote them there: `  12→text`.
fn numbered(text: &str) -> Option<Vec<(u64, &str)>> {
    let mut all = Vec::new();
    for line in text.lines() {
        // What the engine adds at the end is not in the file.
        if line.starts_with("<system-reminder>") {
            break;
        }
        let at = line.find(['→', '\t'])?;
        let number = line[..at].trim().parse().ok()?;
        let mark = line[at..].chars().next().map_or(0, char::len_utf8);
        all.push((number, &line[at + mark..]));
    }
    (!all.is_empty()).then_some(all)
}

/// The pictures that it gave: an engine gives a picture as the parts of a message.
pub fn pictures(result: &str) -> Vec<String> {
    // They are looked for only where there can be one: a text is not read as JSON each time.
    if !result.contains("\"image\"") {
        return Vec::new();
    }
    let Ok(said) = serde_json::from_str::<Value>(result) else {
        return Vec::new();
    };
    let all = match &said {
        Value::Array(all) => all.as_slice(),
        one => std::slice::from_ref(one),
    };
    let picture = |it: &Value| {
        if said_is(it, "type") != "image" {
            return None;
        }
        let source = it.get("source").unwrap_or(it);
        let kinds = ["media_type", "mimeType", "mime_type"];
        let kind = kinds
            .into_iter()
            .map(|name| said_is(source, name))
            .find(|it| !it.is_empty())?;
        let data = source.get("data")?.as_str()?;
        // A drawing can hold a script: only what is made of points is shown.
        let is_shown = matches!(
            kind,
            "image/png" | "image/jpeg" | "image/gif" | "image/webp"
        );
        let is_data = data
            .bytes()
            .all(|it| it.is_ascii_alphanumeric() || b"+/=\n\r".contains(&it));
        (is_shown && is_data && !data.is_empty()).then(|| format!("data:{kind};base64,{data}"))
    };
    all.iter().filter_map(picture).collect()
}

/// What it said next to them.
pub fn beside_pictures(result: &str) -> String {
    let said = serde_json::from_str::<Value>(result).unwrap_or_default();
    let all = said.as_array().into_iter().flatten();
    let all = all.filter(|it| said_is(it, "type") == "text");
    all.map(|it| said_is(it, "text"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Each as wide as the call, and as large as the page once one presses it.
#[component]
pub fn Pictures(all: Vec<String>, name: String) -> impl IntoView {
    let large = RwSignal::new(None::<String>);
    let named = StoredValue::new(name);
    let one = move |src: String| {
        let label = tr!(
            "chatA-messages.bubble.openAttachment",
            name = named.get_value()
        );
        let shown = src.clone();
        view! {
            <button type="button" class="po-picture-opens" aria-label=label on:click=move |_| large.set(Some(src.clone()))>
                <img class="po-picture" src=shown alt=named.get_value() loading="lazy" />
            </button>
        }
    };
    view! {
        {all.into_iter().map(one).collect_view()}
        {move || large.get().map(|src| view! { <Large src=src name=named.get_value() on_close=Callback::new(move |()| large.set(None)) /> })}
    }
}

fn said_is<'a>(it: &'a Value, name: &str) -> &'a str {
    it.get(name).and_then(Value::as_str).unwrap_or_default()
}

pub fn read(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let path = named::path(input).unwrap_or_default();
    let which = range(input);
    let top = head(path, view! { <small>{which}</small> });
    let Some(result) = result.filter(|_| went == Went::Well) else {
        return view! { {top}{answered(result, went)} }.into_any();
    };
    let pictures = pictures(result);
    if !pictures.is_empty() {
        let name = name(input);
        return view! { {top}<Pictures all=pictures name=name /> }.into_any();
    }
    if result.trim().is_empty() {
        let says = tr!("siteChat.toolRender.emptyFile");
        return view! { {top}<p class="po-tool-wait">{says}</p> }.into_any();
    }
    let from = input
        .get("offset")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    let lines = numbered(result).unwrap_or_else(|| (from..).zip(result.lines()).collect());
    let (shown, more) = first(&lines, MOST);
    let text: Vec<&str> = shown.iter().map(|it| it.1).collect();
    let coloured = code::html_lines(code::language_of(path), &text.join("\n"));
    let html = shown.iter().zip(&coloured).map(|(line, html)| {
        Some(Line {
            mark: Mark::Same,
            before: None,
            after: Some(line.0),
            html,
        })
    });
    let html = drawn(html, false);
    view! { {top}<div inner_html=html></div>{more_lines(more)} }.into_any()
}

// ============================================================================
// Write, change
// ============================================================================

pub fn written(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let path = named::path(input).unwrap_or_default();
    let content = said_is(input, "content");
    let lines: Vec<&str> = content.lines().collect();
    let says = trn!(
        "chatA-tools.edit.addedLineOne",
        "chatA-tools.edit.addedLineMany",
        lines.len()
    );
    let top = head(path, view! { <small>{says}</small> });
    let (shown, more) = first(&lines, MOST);
    let coloured = code::html_lines(code::language_of(path), &shown.join("\n"));
    let html = coloured.iter().take(shown.len()).zip(1..).map(|(html, n)| {
        Some(Line {
            mark: Mark::New,
            before: None,
            after: Some(n),
            html,
        })
    });
    let html = drawn(html, false);
    view! { {top}<div inner_html=html></div>{more_lines(more)}{unless_well(result, went)} }
        .into_any()
}

/// What a change that went well says, one sees: only what went wrong is said.
fn unless_well(result: Option<&str>, went: Went) -> Option<AnyView> {
    (went != Went::Well).then(|| answered(result, went))
}

/// Each change that it asks for: what was there, and what takes its place.
pub fn changes(input: &Value) -> Vec<(String, String)> {
    let of = |it: &Value| {
        let (old, new) = (
            it.get("old_string")?.as_str()?,
            it.get("new_string")?.as_str()?,
        );
        Some((old.to_string(), new.to_string()))
    };
    if let Some(all) = input.get("edits").and_then(Value::as_array) {
        return all.iter().filter_map(of).collect();
    }
    if let Some(one) = of(input) {
        return vec![one];
    }
    // A cell of a notebook takes the place of another: what was there is not said.
    let cell = input.get("notebook_path").and(input.get("new_source"));
    let cell = cell.and_then(Value::as_str);
    cell.map(|new| (String::new(), new.to_string()))
        .into_iter()
        .collect()
}

/// How many lines come, and how many go.
pub fn count(all: &[(String, String)]) -> (usize, usize) {
    let marks = all.iter().flat_map(|(old, new)| compared(old, new));
    marks.fold((0, 0), |(added, removed), it| match it.0 {
        Mark::New => (added + 1, removed),
        Mark::Old => (added, removed + 1),
        Mark::Same => (added, removed),
    })
}

/// What stays, what goes, what comes, line by line: the most that can stay does. Each with its rank before, and after.
fn compared(old: &str, new: &str) -> Vec<(Mark, usize, usize)> {
    /// Past this, two long texts are said to have nothing in common: it would be longer to compare them than to read them.
    const TOO_MUCH: usize = 4_000_000;
    let lines = |text: &str| match text {
        "" => Vec::new(),
        text => text.split('\n').map(str::to_string).collect::<Vec<_>>(),
    };
    let (a, b) = (lines(old), lines(new));
    let same = a.iter().zip(&b).take_while(|(a, b)| a == b).count();
    let end = a[same..].iter().rev().zip(b[same..].iter().rev());
    let end = end.take_while(|(a, b)| a == b).count();
    let (left, right) = (&a[same..a.len() - end], &b[same..b.len() - end]);
    let mut all: Vec<_> = (0..same).map(|n| (Mark::Same, n, n)).collect();
    let (n, m) = (left.len(), right.len());
    if n.saturating_mul(m) > TOO_MUCH {
        all.extend((0..n).map(|i| (Mark::Old, same + i, same)));
        all.extend((0..m).map(|j| (Mark::New, same + n, same + j)));
    } else {
        // `longest[i][j]`: how many lines `left[i..]` and `right[j..]` can have in common.
        let mut longest = vec![0u32; (n + 1) * (m + 1)];
        let at = |i: usize, j: usize| i * (m + 1) + j;
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                longest[at(i, j)] = match left[i] == right[j] {
                    true => longest[at(i + 1, j + 1)] + 1,
                    false => longest[at(i + 1, j)].max(longest[at(i, j + 1)]),
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < n || j < m {
            let mark = if i < n && j < m && left[i] == right[j] {
                Mark::Same
            } else if i < n && (j == m || longest[at(i + 1, j)] >= longest[at(i, j + 1)]) {
                Mark::Old
            } else {
                Mark::New
            };
            all.push((mark, same + i, same + j));
            i += usize::from(mark != Mark::New);
            j += usize::from(mark != Mark::Old);
        }
    }
    let (n, m) = (a.len() - end, b.len() - end);
    all.extend((0..end).map(|it| (Mark::Same, n + it, m + it)));
    all
}

/// Those that are drawn: what changes, and a few lines around. `None`: some that did not change are not there.
fn near(all: &[(Mark, usize, usize)]) -> Vec<Option<(Mark, usize, usize)>> {
    let changes: Vec<usize> = (0..all.len()).filter(|n| all[*n].0 != Mark::Same).collect();
    let mut near = Vec::new();
    let mut skipped = false;
    let mut next = 0;
    for (n, it) in all.iter().enumerate() {
        while changes.get(next).is_some_and(|change| *change + AROUND < n) {
            next += 1;
        }
        let is_near = changes
            .get(next)
            .is_some_and(|change| change.abs_diff(n) <= AROUND);
        if is_near {
            if skipped {
                near.push(None);
            }
            near.push(Some(*it));
        }
        skipped = !is_near;
    }
    if skipped && !near.is_empty() {
        near.push(None);
    }
    near
}

fn change(path: &str, old: &str, new: &str) -> AnyView {
    let language = code::language_of(path);
    let sides = [old, new].map(|side| code::html_lines(language, side));
    let all = near(&compared(old, new));
    let (shown, more) = first(&all, MOST);
    let lines = shown.iter().map(|it| {
        it.map(|(mark, before, after)| Line {
            mark,
            before: (mark != Mark::New).then_some(before as u64 + 1),
            after: (mark != Mark::Old).then_some(after as u64 + 1),
            html: match mark {
                Mark::Old => &sides[0][before],
                _ => &sides[1][after],
            },
        })
    });
    let html = drawn(lines, true);
    view! { <div inner_html=html></div>{more_lines(more)} }.into_any()
}

pub fn edited(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let path = named::path(input).unwrap_or_default();
    let all = input.get("replace_all").and_then(Value::as_bool) == Some(true);
    let changes = changes(input);
    let (added, removed) = count(&changes);
    let says = view! {
        {all.then(|| view! { <span class="po-tag-s">{tr!("chatA-tools.edit.replaceAll")}</span> })}
        <span class="po-count-diff">
            {(added > 0).then(|| view! { <b>"+"{added}</b> })}{(removed > 0).then(|| view! { <i>"−"{removed}</i> })}
        </span>
    };
    let top = head(path, says);
    let drawn = changes.iter().map(|(old, new)| change(path, old, new));
    let drawn = drawn.collect_view();
    view! { {top}{drawn}{unless_well(result, went)} }.into_any()
}

/// The difference itself, whatever the name it is given under.
pub fn patch(input: &Value) -> Option<String> {
    let all = [
        input.get("patch"),
        input.get("input"),
        input.get("diff"),
        Some(input),
    ];
    let all = all.into_iter().flatten().filter_map(Value::as_str);
    let mut all = all.filter(|it| it.contains("*** ") || it.contains("@@") || it.contains("\n+"));
    all.next().map(str::to_string)
}

/// The files that it changes.
pub fn patched(input: &Value) -> String {
    let patch = patch(input).unwrap_or_default();
    let names = patch.lines().filter_map(|line| {
        let marks = [
            "*** Update File: ",
            "*** Add File: ",
            "*** Delete File: ",
            "+++ b/",
        ];
        let path = marks.into_iter().find_map(|it| line.strip_prefix(it))?;
        path.trim().rsplit('/').next()
    });
    names.collect::<Vec<_>>().join(", ")
}

pub fn count_patch(patch: &str) -> (usize, usize) {
    let is = |mark: char, head: &str| {
        let lines = patch.lines();
        lines
            .filter(|it| it.starts_with(mark) && !it.starts_with(head))
            .count()
    };
    (is('+', "+++"), is('-', "---"))
}

pub fn patched_with(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let patch = patch(input).unwrap_or_default();
    view! { <Text said=patch kind="diff" />{unless_well(result, went)} }.into_any()
}

/// The line of a file, for a list that shows some of them.
pub fn some_lines(
    path: &str,
    lines: &[(u64, &str)],
    html: impl Fn(&str, &str) -> String,
) -> String {
    let language = code::language_of(path);
    let all: Vec<String> = lines.iter().map(|it| html(language, it.1)).collect();
    let lines = lines.iter().zip(&all).map(|(line, html)| {
        Some(Line {
            mark: Mark::Same,
            before: None,
            after: Some(line.0),
            html,
        })
    });
    drawn(lines, false)
}

pub fn file_head(path: &str) -> AnyView {
    head(path, ()).into_any()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn marks(old: &str, new: &str) -> String {
        let sign = |it: &(Mark, usize, usize)| match it.0 {
            Mark::Same => ' ',
            Mark::Old => '-',
            Mark::New => '+',
        };
        compared(old, new).iter().map(sign).collect()
    }

    #[test]
    fn what_stays_is_not_said_to_change() {
        assert_eq!(marks("a\nb\nc", "a\nx\nc"), " -+ ");
        assert_eq!(marks("a\nb\nc\nd", "a\nc\nd\ne"), " -  +");
        assert_eq!(marks("", "a\nb"), "++");
        assert_eq!(marks("a\nb", ""), "--");
        assert_eq!(marks("a", "a"), " ");
        // Each line has its rank on its own side.
        let all = compared("a\nb\nc", "b\nc\nd");
        assert_eq!(
            all,
            [
                (Mark::Old, 0, 0),
                (Mark::Same, 1, 0),
                (Mark::Same, 2, 1),
                (Mark::New, 3, 2)
            ]
        );
        assert_eq!(count(&[("a\nb".into(), "a\nc\nd".into())]), (2, 1));
    }

    #[test]
    fn far_from_what_changes_nothing_is_drawn() {
        let old: Vec<String> = (0..30).map(|n| n.to_string()).collect();
        let mut new = old.clone();
        new[10] = "x".into();
        let all = near(&compared(&old.join("\n"), &new.join("\n")));
        // A gap, three lines, what goes, what comes, three lines, a gap.
        assert_eq!(all.len(), 1 + 3 + 2 + 3 + 1);
        assert!(all[0].is_none() && all[9].is_none());
        assert!(near(&compared("a", "a")).is_empty());
    }

    #[test]
    fn the_numbers_of_a_file_are_its_own() {
        let said = "    12→fn a() {\n    13→\n    14→}\n\n<system-reminder>x</system-reminder>";
        // An empty line has no number: it is not the file that was numbered.
        assert_eq!(numbered(said), None);
        let said = "    12→fn a() {\n    13→\n    14→}\n<system-reminder>x</system-reminder>";
        assert_eq!(
            numbered(said).unwrap(),
            [(12, "fn a() {"), (13, ""), (14, "}")]
        );
        assert_eq!(numbered("1\tun\n2\tdeux").unwrap()[1], (2, "deux"));
        assert_eq!(numbered("un\tdeux"), None);
        assert_eq!(range(&json!({"offset": 10, "limit": 5})), ":10-14");
    }

    #[test]
    fn a_picture_is_shown_and_nothing_else_that_says_it_is_one() {
        let of = |kind: &str, data: &str| {
            json!([{"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}}]).to_string()
        };
        assert_eq!(
            pictures(&of("image/png", "iVBO==")),
            ["data:image/png;base64,iVBO=="]
        );
        assert_eq!(
            beside_pictures(r#"[{"type":"text","text":"1280 × 720"},{"type":"image"}]"#),
            "1280 × 720"
        );
        assert!(pictures(&of("image/svg+xml", "PHN2Zz4=")).is_empty());
        assert!(pictures(&of("image/png", "\" onerror=\"x")).is_empty());
        assert!(pictures("a text that says \"image\"").is_empty());
    }

    #[test]
    fn several_changes_are_several() {
        let edits = json!({"file_path": "a.rs", "edits": [
            {"old_string": "a", "new_string": "b"}, {"old_string": "c", "new_string": "c\nd"}]});
        assert_eq!(changes(&edits).len(), 2);
        assert_eq!(count(&changes(&edits)), (2, 1));
        assert!(changes(&json!({"file_path": "a"})).is_empty());
        let patch = json!({"input": "*** Begin Patch\n*** Update File: src/a.rs\n@@\n-a\n+b\n+c\n*** End Patch"});
        assert_eq!(patched(&patch), "a.rs");
        assert_eq!(count_patch(&super::patch(&patch).unwrap()), (2, 1));
    }
}
