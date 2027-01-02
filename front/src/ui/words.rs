//! What a text without a title is called: its first line, without its Markdown.

/// The marks of a heading, of a list, of emphasis and of a link go; the words stay.
fn plain(line: &str) -> String {
    let mut line = line.trim();
    let hashes = line.bytes().take_while(|b| *b == b'#').count();
    if (1..=6).contains(&hashes) && line[hashes..].starts_with(char::is_whitespace) {
        line = line[hashes..].trim_start();
    }
    if let Some(rest) = line.strip_prefix(['-', '*', '+', '>'])
        && rest.starts_with(char::is_whitespace)
    {
        line = rest.trim_start();
    }
    without_addresses(&unmarked(line)).trim().to_string()
}

/// Signs that follow each other, and could be around words.
struct Run {
    at: usize,
    long: usize,
    sign: char,
    opens: bool,
    closes: bool,
}

/// Without the signs that are around words, two by two. Those that are in a name, a path or a sum are a part of it:
/// `created_by`, `src/*.rs`, `~/bin`; so is everything that is quoted as code.
fn unmarked(line: &str) -> String {
    let all: Vec<char> = line.chars().collect();
    let mut gone = vec![false; all.len()];
    let mut runs: Vec<Run> = Vec::new();
    let mut n = 0;
    while n < all.len() {
        let sign = all[n];
        let long = all[n..].iter().take_while(|it| **it == sign).count();
        let after = n + long;
        if sign == '`' {
            // Until as many that close it.
            let ends = (after..all.len())
                .find(|at| all[*at..].iter().take_while(|it| **it == '`').count() == long);
            if let Some(ends) = ends {
                gone[n..after].fill(true);
                gone[ends..ends + long].fill(true);
                n = ends + long;
                continue;
            }
        } else if matches!(sign, '*' | '_') || sign == '~' && long == 2 {
            let before = n.checked_sub(1).map(|it| all[it]);
            let next = all.get(after).copied();
            let is_apart = |it: Option<char>| it.is_none_or(|it| !it.is_alphanumeric());
            let is_there = |it: Option<char>| it.is_some_and(|it| !it.is_whitespace());
            runs.push(Run {
                at: n,
                long,
                sign,
                opens: is_there(next) && is_apart(before),
                closes: is_there(before) && is_apart(next),
            });
        }
        n = after;
    }
    let mut open: Vec<&Run> = Vec::new();
    for run in &runs {
        let other = open
            .iter()
            .rposition(|it| it.sign == run.sign && it.long == run.long);
        match other.filter(|_| run.closes) {
            Some(other) => {
                let first = open[other];
                gone[first.at..first.at + first.long].fill(true);
                gone[run.at..run.at + run.long].fill(true);
                open.truncate(other);
            }
            None if run.opens => open.push(run),
            None => {}
        }
    }
    let kept = all.iter().zip(gone).filter(|(_, gone)| !gone);
    kept.map(|(it, _)| *it).collect()
}

/// `[the words](address)` → `the words`.
fn without_addresses(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let link = rest[open..].find("](").and_then(|middle| {
            let middle = open + middle;
            let end = middle + rest[middle..].find(')')?;
            let words = &rest[open + 1..middle];
            (!words.is_empty() && !words.contains(']')).then_some((words, end))
        });
        match link {
            Some((words, end)) => {
                out.push_str(&rest[..open]);
                out.push_str(words);
                rest = &rest[end + 1..];
            }
            None => {
                out.push_str(&rest[..=open]);
                rest = &rest[open + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn lines(text: &str) -> impl Iterator<Item = String> {
    let lines = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("```"));
    lines.map(plain).filter(|line| !line.is_empty())
}

/// The first line that says something. None: the text is empty.
pub fn title(text: &str) -> Option<String> {
    lines(text).next()
}

/// The rest, on one line.
pub fn preview(text: &str) -> String {
    lines(text).skip(1).collect::<Vec<_>>().join(" ")
}

/// What it begins with, on one line: enough to know it by.
pub fn gist(text: &str) -> String {
    const ENOUGH: usize = 240;
    let mut said = String::new();
    for line in lines(text) {
        if !said.is_empty() {
            said.push(' ');
        }
        said.push_str(&line);
        if said.len() >= ENOUGH {
            break;
        }
    }
    said
}

/// Its first letter is a great one.
pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|it| it.to_uppercase().to_string());
    first.unwrap_or_default() + letters.as_str()
}

/// A name of the wire that has no word here: `in_review` → `In review`.
pub fn spelled(name: &str) -> String {
    let said = name.replace('_', " ");
    capital(said.trim())
}

/// The last part of a name of the code: `src/a/b.rs` → `b.rs`, `chat::Manager` → `Manager`.
pub fn last_of(name: &str) -> &str {
    let name = name.trim();
    let after = |by: &str| name.rfind(by).map_or(0, |at| at + by.len());
    let last = &name[after("::").max(after("/"))..];
    if last.is_empty() { name } else { last }
}

/// Whether this is a name of the code, and not words that somebody wrote.
pub fn is_code(name: &str) -> bool {
    let name = name.trim();
    let turns = |two: (char, char)| two.0.is_lowercase() && two.1.is_uppercase();
    !name.contains(char::is_whitespace)
        && (name.contains(['_', '/'])
            || name.contains("::")
            || name.chars().zip(name.chars().skip(1)).any(turns))
}

/// A name of the code, as words: `build_system_prompt` → `Build system prompt`, `HTTPServer` → `HTTP server`.
pub fn of_code(name: &str) -> String {
    let name: Vec<char> = last_of(name).chars().collect();
    let mut words = vec![String::new()];
    for (n, letter) in name.iter().enumerate() {
        if matches!(letter, '_' | '-') {
            words.push(String::new());
            continue;
        }
        let before = n.checked_sub(1).map(|n| name[n]);
        let after = name.get(n + 1);
        // `aB` is two words, and so is `ABc`: its great letters are a word of their own.
        let begins = letter.is_uppercase()
            && before.is_some_and(|it| {
                let is_after = it.is_uppercase() && after.is_some_and(|it| it.is_lowercase());
                it.is_lowercase() || it.is_numeric() || is_after
            });
        if begins {
            words.push(String::new());
        }
        if let Some(word) = words.last_mut() {
            word.push(*letter);
        }
    }
    let is_short_for = |word: &str| word.len() > 1 && !word.chars().any(char::is_lowercase);
    let one = |word: String| match is_short_for(&word) {
        true => word,
        false => word.to_lowercase(),
    };
    let said: Vec<String> = words
        .into_iter()
        .filter(|word| !word.is_empty())
        .map(one)
        .collect();
    capital(&said.join(" "))
}

/// What is left to show under the title: all of it, without what is the title already, as a heading or alone.
pub fn body(text: &str) -> &str {
    let text = text.trim();
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    let is_the_title = title(first).is_some() && title(first) == title(text);
    let after = first.trim_start_matches('#');
    let is_a_heading = after.len() < first.len() && after.starts_with(char::is_whitespace);
    if is_the_title && (is_a_heading || rest.is_empty()) {
        rest.trim()
    } else {
        text
    }
}

/// What is left to show under a title that is said already: a text that begins with it does not say it twice.
pub fn under<'a>(said: &str, text: &'a str) -> &'a str {
    let is_said = title(text).is_some_and(|title| title.eq_ignore_ascii_case(said.trim()));
    if is_said { body(text) } else { text }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_line_is_the_title_and_the_rest_its_preview() {
        let text =
            "\n## Un **index** par domaine\n\n- voir [la note](/n/1)\n```rust\nlet a;\n```\n";
        assert_eq!(title(text).as_deref(), Some("Un index par domaine"));
        assert_eq!(preview(text), "voir la note let a;");
        assert_eq!(title("  \n"), None);
    }

    #[test]
    fn a_name_of_the_code_is_said_in_words() {
        for (name, said) in [
            ("build_system_prompt", "Build system prompt"),
            ("ChatManager", "Chat manager"),
            ("HTTPServer", "HTTP server"),
            ("parseURL", "Parse URL"),
            ("src/a.rs::Foo::on_2ndTry", "On 2nd try"),
            ("main", "Main"),
            ("_", ""),
        ] {
            assert_eq!(of_code(name), said, "{name}");
        }
        assert!(is_code("send_message") && is_code("ChatManager") && is_code("a::b"));
        assert!(!is_code("Chat streaming") && !is_code("chat") && !is_code("PO"));
        assert_eq!(last_of("src/chat/manager.rs"), "manager.rs");
        assert_eq!(last_of("src/chat/"), "src/chat/");
    }

    #[test]
    fn the_heading_that_is_the_title_is_not_said_twice() {
        assert_eq!(
            body("\n# An index\n\nfor each\ndomain\n"),
            "for each\ndomain"
        );
        assert_eq!(body("# An index"), "");
        assert_eq!(body(" An **index** "), "");
        assert_eq!(body("An index\nfor each"), "An index\nfor each");
        assert_eq!(body("#42 is fixed\nat last"), "#42 is fixed\nat last");
    }

    #[test]
    fn a_text_does_not_say_again_the_title_that_it_is_under() {
        assert_eq!(under("The problem", "## The Problem\n\nslow"), "slow");
        assert_eq!(under("The problem", "## Slow\n\nslow"), "## Slow\n\nslow");
        assert_eq!(under("Slow", "Slow, very\nslow"), "Slow, very\nslow");
    }

    #[test]
    fn a_name_of_the_wire_is_written_out() {
        assert_eq!(spelled("in_review"), "In review");
        assert_eq!(spelled("élu"), "Élu");
        assert_eq!(spelled("_"), "");
    }

    #[test]
    fn a_long_text_is_known_by_its_beginning() {
        assert_eq!(gist("# Why\n\nit is **slow**\n"), "Why it is slow");
        let long = "a line of the text\n".repeat(100);
        assert!((240..280).contains(&gist(&long).len()));
    }

    #[test]
    fn what_only_looks_like_markdown_stays() {
        assert_eq!(title("#42 is fixed").as_deref(), Some("#42 is fixed"));
        assert_eq!(title("a[0] and b[1](x").as_deref(), Some("a[0] and b[1](x"));
        assert_eq!(title("-5 degrees").as_deref(), Some("-5 degrees"));
        for said in [
            "create_note writes created_by",
            "src/**/*.rs and *.ts",
            "2 * 3 * 4",
            "~/bin, ~5 min",
            "_private",
            "a ` alone",
        ] {
            assert_eq!(title(said).as_deref(), Some(said));
        }
        for (said, is) in [
            ("**Un** _mot_ ~~faux~~", "Un mot faux"),
            ("(**x**), ***y***", "(x), y"),
            ("`**kwargs` et ``a`b``", "**kwargs et a`b"),
            ("**a_b**", "a_b"),
        ] {
            assert_eq!(title(said).as_deref(), Some(is));
        }
    }
}
