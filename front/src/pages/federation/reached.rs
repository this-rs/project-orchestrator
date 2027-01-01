//! How one says where a tool server is: the command that starts it, its address, or the block that its documentation gives.

use std::collections::BTreeMap;

use po_contract::tool_servers::Reached;
use serde_json::Value;

/// What was understood of what one typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Read {
    /// The name that the block gives it.
    pub name: Option<String>,
    pub reached: Reached,
    /// Its variables, or its headers, as the block gives them.
    pub values: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unread {
    Nothing,
    /// A quote that is not closed, or JSON that is not.
    Broken,
    /// It names no command and no address.
    NoServer,
    /// The block holds several of them.
    Several,
}

/// `npx -y "a server"`, as a terminal reads it: words, and quotes that hold what has spaces in it.
fn words(typed: &str) -> Option<Vec<String>> {
    let (mut all, mut word) = (Vec::new(), None::<String>);
    let mut quote = None;
    let mut letters = typed.chars().peekable();
    while let Some(letter) = letters.next() {
        match (letter, quote) {
            (it, Some(open)) if it == open => quote = None,
            // Before a letter that it does not protect, it is one like the others: `C:\tools`.
            ('\\', open)
                if open != Some('\'')
                    && letters
                        .peek()
                        .is_some_and(|it| matches!(it, '\\' | '"' | '\'' | ' ')) =>
            {
                word.get_or_insert_default().extend(letters.next());
            }
            (it, Some(_)) => word.get_or_insert_default().push(it),
            ('"' | '\'', None) => {
                quote = Some(letter);
                word.get_or_insert_default();
            }
            (it, None) if it.is_whitespace() => all.extend(word.take()),
            (it, None) => word.get_or_insert_default().push(it),
        }
    }
    all.extend(word);
    quote.is_none().then_some(all)
}

/// By its address: those of before end with `/sse`.
fn address(url: &str, is_old: bool) -> Reached {
    let (url, headers) = (url.trim().to_string(), BTreeMap::new());
    match is_old {
        true => Reached::Sse { url, headers },
        false => Reached::StreamableHttp { url, headers },
    }
}

fn looks_old(url: &str) -> bool {
    let path = url.split(['?', '#']).next().unwrap_or_default();
    path.trim_end_matches('/').ends_with("/sse")
}

fn pairs(of: &Value) -> BTreeMap<String, String> {
    let all = of.as_object().into_iter().flatten();
    let says = |value: &Value| match value {
        Value::String(it) => it.clone(),
        other => other.to_string(),
    };
    all.map(|(name, value)| (name.clone(), says(value)))
        .collect()
}

/// One server, as the block of a documentation says it.
fn one(name: Option<&str>, said: &Value) -> Option<Read> {
    let name = name.map(str::to_string);
    if let Some(command) = said["command"].as_str() {
        // Some write the whole line in it.
        let mut line = words(command)?.into_iter();
        let command = line.next()?;
        let args = said["args"].as_array().into_iter().flatten();
        let args = args.filter_map(|it| it.as_str().map(str::to_string));
        return Some(Read {
            name,
            reached: Reached::Stdio {
                command,
                args: line.chain(args).collect(),
                env: BTreeMap::new(),
            },
            values: pairs(&said["env"]),
        });
    }
    let url = said["url"].as_str().or(said["serverUrl"].as_str())?;
    let kind = said["type"].as_str().or(said["transport"].as_str());
    let is_old = kind.map_or_else(|| looks_old(url), |kind| kind == "sse");
    Some(Read {
        name,
        reached: address(url, is_old),
        values: pairs(&said["headers"]),
    })
}

/// The block that one pastes: `{"mcpServers": {"files": {"command": …}}}`, with its first braces or without.
fn block(typed: &str) -> Result<Read, Unread> {
    let whole = typed.trim().trim_end_matches(',');
    let read = |text: &str| serde_json::from_str::<Value>(text).ok();
    let said = read(whole).or_else(|| read(&format!("{{{whole}}}")));
    let said = said.ok_or(Unread::Broken)?;
    if let Some(it) = one(None, &said) {
        return Ok(it);
    }
    let inside = ["mcpServers", "servers", "mcp"];
    let mut all = &said;
    // A server may be called by one of these words.
    let holds = |all: &Value, name: &&str| all.get(name).is_some_and(|it| one(None, it).is_none());
    while let Some(name) = inside.iter().find(|name| holds(all, name)) {
        all = &all[*name];
    }
    let all = all.as_object().ok_or(Unread::NoServer)?;
    let mut all = all.iter().filter_map(|(name, it)| one(Some(name), it));
    match (all.next(), all.next()) {
        (Some(it), None) => Ok(it),
        (Some(_), Some(_)) => Err(Unread::Several),
        (None, _) => Err(Unread::NoServer),
    }
}

pub fn read(typed: &str) -> Result<Read, Unread> {
    let typed = typed.trim();
    if typed.is_empty() {
        return Err(Unread::Nothing);
    }
    if typed.starts_with('{') || (typed.starts_with('"') && typed.contains("\":")) {
        return block(typed);
    }
    let bare = |reached| Read {
        name: None,
        reached,
        values: BTreeMap::new(),
    };
    if typed.starts_with("https://") || typed.starts_with("http://") {
        return match typed.contains(char::is_whitespace) {
            true => Err(Unread::NoServer),
            false => Ok(bare(address(typed, looks_old(typed)))),
        };
    }
    let mut line = words(typed).ok_or(Unread::Broken)?.into_iter();
    let command = line.next().filter(|it| !it.is_empty());
    let command = command.ok_or(Unread::NoServer)?;
    let (args, env) = (line.collect(), BTreeMap::new());
    Ok(bare(Reached::Stdio { command, args, env }))
}

/// The same with what it has to know: the variables of a program, the headers of an address.
pub fn with(reached: Reached, values: BTreeMap<String, String>) -> Reached {
    match reached {
        Reached::Stdio { command, args, .. } => Reached::Stdio {
            command,
            args,
            env: values,
        },
        Reached::Sse { url, .. } => Reached::Sse {
            url,
            headers: values,
        },
        Reached::StreamableHttp { url, .. } => Reached::StreamableHttp {
            url,
            headers: values,
        },
    }
}

/// The other way of speaking to the same address.
pub fn spoken(reached: Reached, as_sse: bool) -> Reached {
    match reached {
        Reached::Sse { url, headers } | Reached::StreamableHttp { url, headers } => match as_sse {
            true => Reached::Sse { url, headers },
            false => Reached::StreamableHttp { url, headers },
        },
        program => program,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(line: &str) -> (String, Vec<String>) {
        match read(line).unwrap().reached {
            Reached::Stdio { command, args, .. } => (command, args),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_command_is_read_as_a_terminal_does() {
        let (command, args) = program(r#"npx -y @scope/files "/My Files" '' a\ b "it's""#);
        assert_eq!(command, "npx");
        assert_eq!(args, ["-y", "@scope/files", "/My Files", "", "a b", "it's"]);
        assert_eq!(program(r"C:\tools\it.exe --x").0, r"C:\tools\it.exe");
        assert_eq!(read("npx \"open"), Err(Unread::Broken));
        assert_eq!(read("  "), Err(Unread::Nothing));
        assert_eq!(read("\"\""), Err(Unread::NoServer));
    }

    #[test]
    fn an_address_says_how_one_speaks_to_it() {
        let read = |url: &str| read(url).unwrap().reached;
        let headers = BTreeMap::new;
        let old = |url: &str| Reached::Sse {
            url: url.into(),
            headers: headers(),
        };
        let new = |url: &str| Reached::StreamableHttp {
            url: url.into(),
            headers: headers(),
        };
        assert_eq!(read("https://a.b/mcp"), new("https://a.b/mcp"));
        assert_eq!(read(" http://a.b/sse/ "), old("http://a.b/sse/"));
        assert_eq!(read("http://a.b/sse?x=1"), old("http://a.b/sse?x=1"));
        assert_eq!(read("https://a.b/assesse"), new("https://a.b/assesse"));
        assert_eq!(spoken(new("https://a.b"), true), old("https://a.b"));
    }

    #[test]
    fn the_block_of_a_documentation_is_read() {
        let block = r#"{"mcpServers": {"github": {"command": "npx", "args": ["-y", "gh"], "env": {"TOKEN": "x", "PORT": 1}}}}"#;
        let it = read(block).unwrap();
        assert_eq!(it.name.as_deref(), Some("github"));
        let values = [("PORT", "1"), ("TOKEN", "x")];
        let values = values.map(|(a, b)| (a.to_string(), b.to_string()));
        assert_eq!(it.values, BTreeMap::from(values));
        // Without its braces, as one copies it from the middle of a page.
        let part = r#""files": {"command": "npx -y files", "args": ["/a"]},"#;
        let it = read(part).unwrap();
        assert_eq!(it.name.as_deref(), Some("files"));
        let args = ["-y", "files", "/a"].map(String::from).to_vec();
        let env = BTreeMap::new();
        let command = "npx".to_string();
        assert_eq!(it.reached, Reached::Stdio { command, args, env });
        // Those of other editors.
        for block in [
            r#"{"servers": {"a": {"type": "http", "url": "https://a.b/mcp", "headers": {"X": "y"}}}}"#,
            r#"{"mcp": {"servers": {"a": {"url": "https://a.b/mcp", "headers": {"X": "y"}}}}}"#,
            r#"{"url": "https://a.b/mcp", "headers": {"X": "y"}}"#,
        ] {
            let it = read(block).unwrap();
            assert!(matches!(it.reached, Reached::StreamableHttp { .. }));
            assert_eq!(it.values["X"], "y", "{block}");
        }
        let two = r#"{"mcpServers": {"a": {"command": "a"}, "b": {"command": "b"}}}"#;
        assert_eq!(read(two), Err(Unread::Several));
        let named = r#"{"mcpServers": {"mcp": {"command": "a"}}}"#;
        assert_eq!(read(named).unwrap().name.as_deref(), Some("mcp"));
        assert_eq!(read(r#"{"a": 1}"#), Err(Unread::NoServer));
        assert_eq!(read(r#"{"a": "#), Err(Unread::Broken));
    }
}
