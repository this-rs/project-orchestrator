//! Which machine shows a piece of work, from the words that somebody gave it.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use serde_json::Value;

use crate::machines::NAMES;

/// Words that say nothing of what a thing is.
const EMPTY: &str = "a au aux avec ce ces d de des du en et l la le les ou par pour sa se ses son sur un une an and as at by \
                     for from in is it its of on or the to with";

struct Meaning {
    name: &'static str,
    /// Its own words and those that call for it; what it shows says less.
    words: BTreeSet<String>,
    shows: BTreeSet<String>,
    /// Several words that mean it together.
    said: Vec<String>,
}

/// In small letters, without accents, one space between two words.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for letter in text.chars().flat_map(char::to_lowercase) {
        match letter {
            'à'..='å' => out.push('a'),
            'ç' => out.push('c'),
            'è'..='ë' => out.push('e'),
            'ì'..='ï' => out.push('i'),
            'ñ' => out.push('n'),
            'ò'..='ö' => out.push('o'),
            'ù'..='ü' => out.push('u'),
            'œ' => out.push_str("oe"),
            'æ' => out.push_str("ae"),
            // Written apart from its letter.
            '\u{300}'..='\u{36f}' => {}
            'a'..='z' | '0'..='9' => out.push(letter),
            _ if out.ends_with(' ') || out.is_empty() => {}
            _ => out.push(' '),
        }
    }
    out.trim_end().to_string()
}

fn words(text: &str) -> BTreeSet<String> {
    let says = |it: &&str| it.len() > 1 && !EMPTY.split(' ').any(|empty| empty == *it);
    plain(text)
        .split(' ')
        .filter(says)
        .map(str::to_string)
        .collect()
}

fn all() -> &'static [Meaning] {
    static ALL: OnceLock<Vec<Meaning>> = OnceLock::new();
    ALL.get_or_init(|| {
        let said: Value = serde_json::from_str(include_str!("meanings.json")).unwrap_or_default();
        let one = |name: &'static str| {
            let calls = said[name]["keywords"].as_array().into_iter().flatten();
            let calls: Vec<&str> = calls.filter_map(Value::as_str).collect();
            Meaning {
                name,
                words: words(&format!("{name} {}", calls.join(" "))),
                shows: words(said[name]["means"].as_str().unwrap_or_default()),
                said: calls
                    .iter()
                    .map(|it| plain(it))
                    .filter(|it| it.contains(' '))
                    .collect(),
            }
        };
        NAMES.into_iter().map(one).collect()
    })
}

/// How well a word is known: as it is, or by how it begins.
fn known(all: &BTreeSet<String>, word: &str, [whole, begun]: [f64; 2]) -> f64 {
    let begins = |it: &String| {
        let (short, long) = if it.len() <= word.len() {
            (it.as_str(), word)
        } else {
            (word, it.as_str())
        };
        short.len() >= 4 && long.starts_with(short)
    };
    match all.contains(word) {
        true => whole,
        false if all.iter().any(begins) => begun,
        false => 0.0,
    }
}

/// The machine for these words; tasks that wait for each other when they call for none.
pub fn machine(text: &str) -> &'static str {
    let (asked, whole) = (words(text), format!(" {} ", plain(text)));
    let score = |it: &Meaning| {
        let one = |word: &String| {
            known(&it.words, word, [3.0, 2.0]).max(known(&it.shows, word, [1.0, 0.5]))
        };
        let together = it
            .said
            .iter()
            .filter(|said| whole.contains(&format!(" {said} ")));
        asked.iter().map(one).sum::<f64>() + 2.0 * together.count() as f64
    };
    let mut best = ("dependency-graph", 0.0);
    for it in all() {
        let score = score(it);
        if score > best.1 {
            best = (it.name, score);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_call_for_a_machine() {
        assert!(all()
            .iter()
            .all(|it| !it.words.is_empty() && !it.shows.is_empty()));
        for (text, name) in [
            ("Exécution parallèle des essais", "parallel-lanes"),
            ("Ask for permission before a push", "consent-gate"),
            (
                "Mémoire : relier les notes à une décision",
                "knowledge-graph",
            ),
            ("Une procédure pas à pas", "stair-procedure"),
            ("Choisir le modèle", "model-selector"),
            ("xyzzy", "dependency-graph"),
            ("", "dependency-graph"),
        ] {
            assert_eq!(machine(text), name, "{text}");
        }
    }

    #[test]
    fn letters_are_the_same_with_or_without_their_marks() {
        assert_eq!(plain("  L’Œuvre — ÉTÉ, 2e\u{301} !"), "l oeuvre ete 2e");
    }
}
