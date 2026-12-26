//! The words of the screens, in the language of whoever looks at them.
//!
//! One file for each language (`texts/<code>.json`): flat, `"where.what": "words {name}"`. English is compiled in, and
//! stands for whatever another language does not have. The choice is the one of the React screens (`po.locale`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use crate::moment::Month;

include!(concat!(env!("OUT_DIR"), "/names.rs"));

const ENGLISH: &str = include_str!("../texts/en.json");

/// Where the choice is kept.
const KEPT_AT: &str = "po.locale";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Language {
    pub code: &'static str,
    /// Its name, in itself.
    pub name: &'static str,
    /// What `<html lang>` says.
    pub tag: &'static str,
    pub right_to_left: bool,
}

const fn left(code: &'static str, name: &'static str, tag: &'static str) -> Language {
    Language {
        code,
        name,
        tag,
        right_to_left: false,
    }
}

pub const LANGUAGES: [Language; 13] = [
    left("en", "English", "en"),
    left("fr", "Français", "fr"),
    left("es", "Español", "es"),
    left("pt", "Português (Brasil)", "pt-BR"),
    left("de", "Deutsch", "de"),
    left("zh", "简体中文", "zh-Hans"),
    left("ja", "日本語", "ja"),
    left("ko", "한국어", "ko"),
    left("vi", "Tiếng Việt", "vi"),
    left("ru", "Русский", "ru"),
    left("uk", "Українська", "uk"),
    left("hi", "हिन्दी", "hi"),
    Language {
        code: "ar",
        name: "العربية",
        tag: "ar",
        right_to_left: true,
    },
];

pub struct Texts {
    pub language: Language,
    words: HashMap<String, String>,
}

static TEXTS: OnceLock<Arc<Texts>> = OnceLock::new();

type Words = HashMap<String, String>;

fn english() -> Words {
    serde_json::from_str(ENGLISH).unwrap_or_default()
}

impl Texts {
    /// English, under what a language has.
    pub fn over_english(language: Language, theirs: Option<Words>) -> Self {
        let mut words = english();
        for (name, text) in theirs.into_iter().flatten() {
            if !text.trim().is_empty() {
                words.insert(name, text);
            }
        }
        Self { language, words }
    }

    pub fn say(&self, name: &str, with: &[(&str, String)]) -> String {
        let Some(text) = self.words.get(name) else {
            return name.to_string();
        };
        fill(text, with)
    }
}

/// Puts what is known in the place of each `{name}`.
fn fill(text: &str, with: &[(&str, String)]) -> String {
    let mut said = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('{') {
        said.push_str(&rest[..at]);
        let inside = &rest[at + 1..];
        let known = inside.find('}').and_then(|end| {
            let (_, value) = with.iter().find(|(name, _)| *name == &inside[..end])?;
            Some((end, value))
        });
        match known {
            Some((end, value)) => {
                said.push_str(value);
                rest = &inside[end + 1..];
            }
            None => {
                said.push('{');
                rest = inside;
            }
        }
    }
    said.push_str(rest);
    said
}

pub fn current() -> Arc<Texts> {
    let english = || Arc::new(Texts::over_english(LANGUAGES[0], None));
    TEXTS.get_or_init(english).clone()
}

/// The language of `pt-BR` is `pt`; none when it is not one of ours.
pub fn of_tag(tag: &str) -> Option<Language> {
    let base = tag.split(['-', '_']).next().unwrap_or_default();
    let ours = |known: &&Language| known.code.eq_ignore_ascii_case(base);
    LANGUAGES.iter().find(ours).copied()
}

/// What was chosen, else the first of the browser's that is one of ours, else English.
fn wanted() -> Language {
    let window = web_sys::window();
    let kept = window.as_ref().and_then(|w| w.local_storage().ok()?);
    let kept = kept.and_then(|kept| kept.get_item(KEPT_AT).ok()?);
    if let Some(chosen) = kept.and_then(|code| of_tag(&code)) {
        return chosen;
    }
    let theirs = window
        .map(|w| w.navigator().languages())
        .unwrap_or_default();
    let mut ours = theirs.iter().filter_map(|tag| of_tag(&tag.as_string()?));
    ours.next().unwrap_or(LANGUAGES[0])
}

/// Reads the words, once, before anything is drawn. A language that cannot be read leaves English.
pub async fn open() {
    let language = wanted();
    let theirs = match language.code {
        "en" => None,
        code => read(code).await,
    };
    let _ = TEXTS.set(Arc::new(Texts::over_english(language, theirs)));
    if let Some(html) = web_sys::window().and_then(|w| w.document()?.document_element()) {
        let _ = html.set_attribute("lang", language.tag);
        let side = if language.right_to_left { "rtl" } else { "ltr" };
        let _ = html.set_attribute("dir", side);
    }
}

async fn read(code: &str) -> Option<Words> {
    let at = format!("{}/texts/{code}.json", crate::nav::BASE);
    let answer = gloo_net::http::Request::get(&at).send().await.ok()?;
    let words = answer.text().await.ok()?;
    serde_json::from_str(&words).ok()
}

/// Keeps the choice, and draws everything again in that language.
pub fn choose(language: Language) {
    let Some(window) = web_sys::window() else {
        return;
    };
    if let Ok(Some(kept)) = window.local_storage() {
        let _ = kept.set_item(KEPT_AT, language.code);
    }
    let _ = window.location().reload();
}

/// What goes in the text of this name, when there is one. Asked when the screens are compiled.
const fn holes(name: &str) -> Option<&'static [&'static str]> {
    let (mut low, mut high) = (0, NAMES.len());
    while low < high {
        let middle = low + (high - low) / 2;
        match compare(NAMES[middle].0.as_bytes(), name.as_bytes()) {
            0 => return Some(NAMES[middle].1),
            -1 => low = middle + 1,
            _ => high = middle,
        }
    }
    None
}

pub const fn is_a_name(name: &str) -> bool {
    holes(name).is_some()
}

/// Whether all that goes in the text of this name is given.
pub const fn is_filled(name: &str, given: &[&str]) -> bool {
    let Some(holes) = holes(name) else {
        return false;
    };
    let mut hole = 0;
    while hole < holes.len() {
        let mut at = 0;
        while at < given.len() && compare(given[at].as_bytes(), holes[hole].as_bytes()) != 0 {
            at += 1;
        }
        if at == given.len() {
            return false;
        }
        hole += 1;
    }
    true
}

const fn compare(one: &[u8], other: &[u8]) -> i8 {
    let mut at = 0;
    while at < one.len() && at < other.len() {
        if one[at] != other[at] {
            return if one[at] < other[at] { -1 } else { 1 };
        }
        at += 1;
    }
    if one.len() == other.len() {
        0
    } else if one.len() < other.len() {
        -1
    } else {
        1
    }
}

/// A text by its name, with what goes in it: `tr!("ui.time.minutes", n = 3)`. A name that is not in `texts/en.json`, or a
/// text that lacks what goes in it, does not compile.
#[macro_export]
macro_rules! tr {
    ($name:literal $(, $with:ident = $value:expr)* $(,)?) => {{
        const _: () = assert!($crate::texts::is_a_name($name), "there is no such text in texts/en.json");
        const _: () = assert!($crate::texts::is_filled($name, &[$(stringify!($with)),*]), "what goes in this text is not given");
        $crate::texts::current().say($name, &[$((stringify!($with), $value.to_string())),*])
    }};
}

/// One, or several: `trn!("….one", "….other", 3)`, with `{n}` or `{count}` in it.
#[macro_export]
macro_rules! trn {
    ($one:literal, $other:literal, $n:expr) => {{
        let n = $n;
        if n == 1 {
            $crate::tr!($one, n = n, count = n)
        } else {
            $crate::tr!($other, n = n, count = n)
        }
    }};
}

pub fn month(month: Month) -> String {
    match month.0 {
        1 => tr!("ui.time.months.jan"),
        2 => tr!("ui.time.months.feb"),
        3 => tr!("ui.time.months.mar"),
        4 => tr!("ui.time.months.apr"),
        5 => tr!("ui.time.months.may"),
        6 => tr!("ui.time.months.jun"),
        7 => tr!("ui.time.months.jul"),
        8 => tr!("ui.time.months.aug"),
        9 => tr!("ui.time.months.sep"),
        10 => tr!("ui.time.months.oct"),
        11 => tr!("ui.time.months.nov"),
        _ => tr!("ui.time.months.dec"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_known_or_is_not() {
        assert!(is_a_name("ui.time.now"));
        assert!(!is_a_name("ui.time.nowhere"));
        assert!(!is_a_name(""));
        assert!(is_filled("ui.time.minutes", &["n"]));
        assert!(!is_filled("ui.time.minutes", &["count"]));
    }

    #[test]
    fn what_is_known_takes_its_place_and_the_rest_stays() {
        let with = [("n", "3".to_string())];
        assert_eq!(fill("{n} of {all}, {n}", &with), "3 of {all}, 3");
        assert_eq!(fill("nothing", &with), "nothing");
        assert_eq!(fill("{ {n}", &with), "{ 3");
    }

    #[test]
    fn the_tag_of_a_browser_says_the_language() {
        assert_eq!(of_tag("pt-BR").unwrap().code, "pt");
        assert_eq!(of_tag("zh-Hans-CN").unwrap().code, "zh");
        assert_eq!(of_tag("FR").unwrap().code, "fr");
        assert_eq!(of_tag("nl"), None);
    }
}
