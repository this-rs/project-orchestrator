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
    let said: String = line
        .chars()
        .filter(|c| !matches!(c, '*' | '_' | '`' | '~'))
        .collect();
    without_addresses(&said).trim().to_string()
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
    }
}
