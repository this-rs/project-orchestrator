//! What one names while one writes: `#plan:0f3c…` for a thing, `@skill:…` for who does something. A few letters after the
//! sign look for one; its name is in the text from then on, and goes with the message.

use serde::Deserialize;
use uuid::Uuid;

/// So many go with a message.
pub const MOST: usize = 20;
/// More letters than that are a sentence.
const LONGEST: usize = 100;

/// A kind that the server knows how to find: `GET /api/refs/kinds`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Kind {
    pub kind: String,
    /// `#`, `@`.
    pub sigil: String,
    #[serde(default)]
    pub id_format: String,
    /// It is found inside a project only.
    #[serde(default)]
    pub sensitive: bool,
    #[serde(default = "yes")]
    pub searchable: bool,
}

fn yes() -> bool {
    true
}

/// What is being looked for, in the text.
#[derive(Debug, Clone, PartialEq)]
pub struct Asked {
    /// From its sign to where one writes.
    pub start: usize,
    pub end: usize,
    pub sign: char,
    /// `#rfc graph`: that kind alone.
    pub kind: Option<String>,
    pub said: String,
}

/// Something that the text names.
#[derive(Debug, Clone, PartialEq)]
pub struct Named {
    pub kind: String,
    pub id: String,
    pub start: usize,
    pub end: usize,
}

/// Whether what follows is in a block of code, or between two back quotes of its line.
fn is_in_code(before: &str) -> bool {
    let (lines, line) = before.rsplit_once('\n').unwrap_or(("", before));
    let fences = lines.lines().filter(|it| {
        let it = it.trim_start();
        it.starts_with("```") || it.starts_with("~~~")
    });
    fences.count() % 2 == 1 || line.matches('`').count() % 2 == 1
}

/// A sign begins something after a space or what opens, and never inside a word or an address.
fn begins(before: &str) -> bool {
    before
        .chars()
        .next_back()
        .is_none_or(|it| it.is_whitespace() || "([{>\"'«".contains(it))
}

/// What is being looked for where one writes, `at` bytes from the start.
pub fn asked(text: &str, at: usize, kinds: &[Kind]) -> Option<Asked> {
    let before = text.get(..at)?;
    let line = before.rfind('\n').map_or(0, |it| it + 1);
    let start = line + before[line..].rfind(['#', '@'])?;
    let sign = before[start..].chars().next()?;
    let said = &before[start + 1..];
    if !begins(&before[..start]) || is_in_code(&before[..start]) || said.chars().count() > LONGEST {
        return None;
    }
    let (kind, said) = match said.split_once(char::is_whitespace) {
        None => (None, said),
        // One space is said: the one after the name of a kind.
        Some((kind, said)) if !said.contains(char::is_whitespace) => {
            let of = |it: &&Kind| it.kind.eq_ignore_ascii_case(kind) && it.sigil.starts_with(sign);
            (Some(kinds.iter().find(of)?.kind.clone()), said)
        }
        Some(_) => return None,
    };
    // `#plan:…` is a name already. `## ` is a title, and `#12` a number.
    let is_a_number = kind.is_none()
        && sign == '#'
        && !said.is_empty()
        && said.bytes().all(|it| it.is_ascii_digit());
    if said.contains([':', '#', '@']) || is_a_number {
        return None;
    }
    Some(Asked {
        start,
        end: at,
        sign,
        kind,
        said: said.to_string(),
    })
}

/// How long the name of a thing is at the start of `said`, by how its kind is named.
fn id_of<'a>(said: &'a str, kind: &Kind) -> Option<&'a str> {
    let is_a_uuid = |it: &str| Uuid::parse_str(it).is_ok_and(|it| !it.is_nil());
    match kind.id_format.as_str() {
        "" | "uuid" => said.get(..36).filter(|it| is_a_uuid(it)),
        "url" => {
            let it = until_space(said);
            (it.starts_with("https://") || it.starts_with("http://")).then_some(it)
        }
        // `<project>:<commit>`, `<project>:<path>`
        _ => {
            let it = until_space(said);
            let (project, rest) = it.split_once(':')?;
            (is_a_uuid(project) && !rest.is_empty()).then_some(it)
        }
    }
}

/// What ends a sentence is not in the name that it ends with.
fn until_space(said: &str) -> &str {
    let said = said.split(char::is_whitespace).next().unwrap_or_default();
    said.trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '}', '"', '\'', '»'])
}

/// All that the text names, in order.
pub fn named(text: &str, kinds: &[Kind]) -> Vec<Named> {
    let mut all: Vec<Named> = Vec::new();
    for (start, sign) in text.match_indices(['#', '@']) {
        let is_inside = all.last().is_some_and(|it| start < it.end);
        if is_inside || !begins(&text[..start]) || is_in_code(&text[..start]) {
            continue;
        }
        let said = &text[start + 1..];
        let found = kinds.iter().filter(|it| it.sigil == sign).find_map(|kind| {
            let id = said.strip_prefix(kind.kind.as_str())?.strip_prefix(':')?;
            Some((kind, id_of(id, kind)?))
        });
        if let Some((kind, id)) = found {
            all.push(Named {
                kind: kind.kind.clone(),
                id: id.to_string(),
                start,
                end: start + 1 + kind.kind.len() + 1 + id.len(),
            });
        }
    }
    all
}

/// The text with a name in the place of what was looked for, and where one goes on writing.
pub fn with_name(text: &str, asked: &Asked, name: &str) -> (String, usize) {
    let (before, after) = (&text[..asked.start], &text[asked.end..]);
    let gap = if after.starts_with(' ') || name.is_empty() {
        ""
    } else {
        " "
    };
    let at = before.len() + name.len() + if name.is_empty() { 0 } else { 1 };
    (format!("{before}{name}{gap}{after}"), at)
}

/// The text with one more name, at its end, where one goes on writing.
pub fn with_one_more(text: &str, name: &str) -> String {
    let gap = match text.chars().next_back() {
        Some(last) if !last.is_whitespace() => " ",
        _ => "",
    };
    format!("{text}{gap}{name} ")
}

/// The text without something that it names, and without the space that was there for it.
pub fn without(text: &str, kind: &str, id: &str, kinds: &[Kind]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for it in named(text, kinds) {
        if it.kind != kind || !it.id.eq_ignore_ascii_case(id) {
            continue;
        }
        out.push_str(&text[from..it.start]);
        from = it.end;
        if (out.is_empty() || out.ends_with(char::is_whitespace)) && text[from..].starts_with(' ') {
            from += 1;
        }
    }
    out.push_str(&text[from..]);
    out
}

/// A title that was made of a message, without the names of things that are only numbers: `Où en est-il ? #plan:0f3c…`. It
/// can be cut in the middle of one. `kind` says what a title is called that has nothing else.
pub fn without_numbers(text: &str, kind: impl Fn(&str) -> String) -> String {
    let number = |said: &str| {
        let is_in = |it: char| it.is_ascii_hexdigit() || it == '-';
        let long = said.find(|it| !is_in(it)).unwrap_or(said.len());
        let is_cut = said[long..].trim_end_matches(['…', '.']).is_empty();
        (long == 36 || (is_cut && (1..36).contains(&long))).then_some(long)
    };
    let (mut out, mut from, mut first) = (String::with_capacity(text.len()), 0, None);
    for (at, _) in text.match_indices(['#', '@']) {
        if at < from || !begins(&text[..at]) {
            continue;
        }
        let said = &text[at + 1..];
        let Some((name, rest)) = said.split_once(':') else {
            break;
        };
        let is_a_kind =
            !name.is_empty() && name.bytes().all(|it| it.is_ascii_lowercase() || it == b'_');
        if let Some(long) = number(rest).filter(|_| is_a_kind) {
            out.push_str(&text[from..at]);
            from = at + 1 + name.len() + 1 + long;
            first = first.or(Some(name));
        }
    }
    let Some(first) = first else {
        return text.to_string();
    };
    out.push_str(&text[from..]);
    let said = out.split_whitespace().collect::<Vec<_>>().join(" ");
    match said.trim_matches(['…', ' ']).is_empty() {
        true => kind(first),
        false => said,
    }
}

/// The browser counts in UTF-16.
pub fn byte_at(text: &str, units: u32) -> usize {
    let mut left = units as usize;
    for (at, it) in text.char_indices() {
        if left < it.len_utf16() {
            return at;
        }
        left -= it.len_utf16();
    }
    text.len()
}

pub fn units_before(text: &str, at: usize) -> u32 {
    text[..at].encode_utf16().count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "0f3c2a10-0000-4000-8000-000000000000";

    fn kinds() -> Vec<Kind> {
        let kind = |kind: &str, sigil: &str, id_format: &str| Kind {
            kind: kind.into(),
            sigil: sigil.into(),
            id_format: id_format.into(),
            sensitive: sigil == "@",
            searchable: true,
        };
        vec![
            kind("plan", "#", "uuid"),
            kind("rfc", "#", "uuid"),
            kind("file", "#", "project_path"),
            kind("skill", "@", "uuid"),
        ]
    }

    fn at_the_end(text: &str) -> Option<(char, Option<String>, String)> {
        asked(text, text.len(), &kinds()).map(|it| (it.sign, it.kind, it.said))
    }

    #[test]
    fn a_sign_and_a_few_letters_look_for_something() {
        let is = |sign, kind: Option<&str>, said: &str| {
            Some((sign, kind.map(str::to_string), said.to_string()))
        };
        assert_eq!(at_the_end("Voir #"), is('#', None, ""));
        assert_eq!(at_the_end("é (#gra"), is('#', None, "gra"));
        assert_eq!(at_the_end("#RFC gra"), is('#', Some("rfc"), "gra"));
        assert_eq!(at_the_end("@"), is('@', None, ""));
        assert_eq!(at_the_end("@skill rev"), is('@', Some("skill"), "rev"));
        for no in [
            "a#b",
            "https://a.b/#c",
            "#12",
            "# titre",
            "#mot suite encore",
            "`#a",
            "```\n#a",
            "moi@a.b",
            "##",
            &format!("#plan:{ID}"),
        ] {
            assert_eq!(at_the_end(no), None, "{no}");
        }
        // Where one writes, and not at the end of the text.
        let it = asked("a #gr et la suite", 5, &kinds()).unwrap();
        assert_eq!((it.start, it.end, it.said.as_str()), (2, 5, "gr"));
    }

    #[test]
    fn what_a_text_names_goes_with_it() {
        let text = format!(
            "é #plan:{ID}, `#plan:{ID}` #file:{ID}:src/a.rs. x#plan:{ID} #plan:0 @skill:{ID}"
        );
        let all: Vec<_> = named(&text, &kinds());
        let said: Vec<_> = all.iter().map(|it| &text[it.start..it.end]).collect();
        assert_eq!(
            said,
            [
                format!("#plan:{ID}"),
                format!("#file:{ID}:src/a.rs"),
                format!("@skill:{ID}")
            ]
        );
    }

    #[test]
    fn a_name_takes_the_place_of_what_was_looked_for() {
        let text = "é #gr et";
        let it = asked(text, 6, &kinds()).unwrap();
        assert_eq!(
            with_name(text, &it, "#plan:1"),
            ("é #plan:1 et".to_string(), 11)
        );
        let it = asked("#gr", 3, &kinds()).unwrap();
        assert_eq!(
            with_name("#gr", &it, "#plan:1"),
            ("#plan:1 ".to_string(), 8)
        );
        let text = format!("a #plan:{ID} b #plan:{ID}");
        assert_eq!(without(&text, "plan", ID, &kinds()), "a b ");
    }

    #[test]
    fn a_title_has_no_number_in_it() {
        let of = |text: &str| without_numbers(text, |it| format!("<{it}>"));
        assert_eq!(of(&format!("Où en est-il ? #plan:{ID}")), "Où en est-il ?");
        assert_eq!(
            of(&format!("Relis #task:{ID} et @skill:{ID} vite")),
            "Relis et vite"
        );
        assert_eq!(
            of("Où en est-il ? #plan:74bf3464-c6d9…"),
            "Où en est-il ? …"
        );
        assert_eq!(of(&format!("#plan:{ID} ")), "<plan>");
        for text in [
            "Le ticket #12",
            "#plan: à faire",
            "a@b.c: oui",
            "#titre",
            "C# : #ff0:abc d",
        ] {
            assert_eq!(of(text), text);
        }
    }

    #[test]
    fn the_browser_counts_otherwise() {
        let text = "é😀a";
        assert_eq!(byte_at(text, 0), 0);
        assert_eq!(byte_at(text, 1), 2);
        assert_eq!(byte_at(text, 3), 6);
        assert_eq!(byte_at(text, 9), 7);
        assert_eq!(units_before(text, 6), 3);
    }
}
