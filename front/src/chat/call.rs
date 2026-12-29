//! What a tool is called, and what it is called with, in one line and in full.

use serde_json::Value;

use crate::ui::words::spelled;

/// So much of what a call gave is drawn before one asks for the rest.
pub const FOLDED: usize = 4_000;

/// The end of a path says which file it is.
fn short(path: &str) -> String {
    let mut parts: Vec<&str> = path
        .rsplit('/')
        .filter(|it| !it.is_empty())
        .take(2)
        .collect();
    parts.reverse();
    match parts.is_empty() {
        true => path.to_string(),
        false => parts.join("/"),
    }
}

fn first_line(said: &str) -> String {
    const MOST: usize = 120;
    let line = said.trim().lines().next().unwrap_or_default().trim();
    match line.char_indices().nth(MOST) {
        Some((end, _)) => format!("{}…", &line[..end]),
        None => line.to_string(),
    }
}

/// A command is a text, or its words.
pub fn command(input: &Value) -> Option<String> {
    let said = input.get("command").or_else(|| input.get("cmd"))?;
    match said {
        Value::String(said) => Some(said.clone()),
        Value::Array(words) => {
            let words: Option<Vec<&str>> = words.iter().map(Value::as_str).collect();
            words.map(|words| words.join(" "))
        }
        _ => None,
    }
}

/// Its name: that of the server for one that another server gives, and what it does when it does several things.
pub fn name(tool: &str, input: &Value) -> String {
    let action = input.get("action").and_then(Value::as_str);
    let mut parts = tool.split("__").filter(|it| !it.is_empty());
    let named = match parts.next() {
        Some("mcp") => {
            let (server, tool) = (parts.next(), parts.collect::<Vec<_>>().join(" "));
            let server = server.map(spelled).unwrap_or_default();
            match tool.is_empty() {
                true => server,
                false => format!("{server} · {}", spelled(&tool)),
            }
        }
        _ => tool.to_string(),
    };
    match action {
        Some(action) => format!("{named} · {}", spelled(action)),
        None => named,
    }
}

/// What a tool is called where nothing else is known of the call. This server lends the tools of the engine under its own name.
pub fn tool_named(tool: &str) -> String {
    let bare = tool.strip_prefix("mcp__nexus__").unwrap_or(tool);
    name(bare, &Value::Null)
}

/// What tells this call from another of the same tool.
pub fn gist(input: &Value) -> String {
    let said = |name: &str| {
        let said = input.get(name).and_then(Value::as_str).map(str::trim);
        said.filter(|it| !it.is_empty())
    };
    if let Some(description) = said("description") {
        return first_line(description);
    }
    if let Some(command) = command(input) {
        return first_line(&command);
    }
    if let Some(path) = ["file_path", "notebook_path", "path"]
        .into_iter()
        .find_map(said)
    {
        return short(path);
    }
    let named = [
        "pattern", "query", "q", "url", "title", "name", "slug", "prompt", "content", "message",
    ];
    let named = named.into_iter().find_map(said);
    let any = || {
        let all = input.as_object()?;
        let mut all = all.iter().filter(|(name, _)| *name != "action");
        all.find_map(|(_, it)| it.as_str().filter(|it| !it.trim().is_empty()))
    };
    first_line(named.or_else(any).unwrap_or_default())
}

/// All that it is called with: a command as it is typed, what is changed as it is written, the rest as it is.
pub fn whole(input: &Value) -> String {
    if input.is_null() || input.as_object().is_some_and(serde_json::Map::is_empty) {
        return String::new();
    }
    if let Some(command) = command(input) {
        return command;
    }
    serde_json::to_string_pretty(input).unwrap_or_default()
}

/// The two sides of a change, when it is one.
pub fn change(input: &Value) -> Option<(String, String)> {
    let said = |name: &str| input.get(name).and_then(Value::as_str).map(str::to_string);
    match (said("old_string"), said("new_string"), said("content")) {
        (Some(old), Some(new), _) => Some((old, new)),
        (None, None, Some(new)) if input.get("file_path").is_some() => Some((String::new(), new)),
        _ => None,
    }
}

/// The file that it is about, by its whole path: who allows a call has to know exactly which one.
pub fn path(input: &Value) -> Option<&str> {
    let all = ["file_path", "notebook_path", "path"];
    all.into_iter()
        .find_map(|name| input.get(name).and_then(Value::as_str))
}

/// What the command, or the two sides of a change, do not say: a sandbox that is left, a time, every place at once.
/// `known` is what is already said beside.
pub fn rest(input: &Value, known: &[&str]) -> String {
    let said: &[&str] = match (command(input), change(input)) {
        (Some(_), _) => &["command", "cmd", "description"],
        (_, Some(_)) => &[
            "file_path",
            "old_string",
            "new_string",
            "content",
            "description",
        ],
        _ => return String::new(),
    };
    let all = input.as_object().into_iter().flatten();
    let is_said = |name: &str| said.contains(&name) || known.contains(&name);
    let rest = all.filter(|(name, _)| !is_said(name));
    let rest: serde_json::Map<String, Value> =
        rest.map(|(name, it)| (name.clone(), it.clone())).collect();
    match rest.is_empty() {
        true => String::new(),
        false => serde_json::to_string_pretty(&rest).unwrap_or_default(),
    }
}

/// The start of a long text, and whether there is more.
pub fn folded(said: &str) -> (&str, bool) {
    match said.char_indices().nth(FOLDED) {
        Some((end, _)) => (&said[..end], true),
        None => (said, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_call_is_told_from_another_in_one_line() {
        let said = |tool: &str, input: Value| (name(tool, &input), gist(&input));
        let of = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(
            said("Bash", json!({"command": "cargo test\nls"})),
            of("Bash", "cargo test")
        );
        assert_eq!(
            said(
                "Bash",
                json!({"command": "ls", "description": "List the files"})
            ),
            of("Bash", "List the files")
        );
        assert_eq!(
            said("shell", json!({"command": ["git", "status"]})),
            of("shell", "git status")
        );
        assert_eq!(
            said("Read", json!({"file_path": "/a/b/src/main.rs"})),
            of("Read", "src/main.rs")
        );
        assert_eq!(
            said(
                "mcp__project-orchestrator__task",
                json!({"action": "create", "title": "Write it"})
            ),
            of("Project-orchestrator · Task · Create", "Write it")
        );
        assert_eq!(
            said("Odd", json!({"n": 1, "what": "this"})),
            of("Odd", "this")
        );
        assert_eq!(said("Nothing", json!({})), of("Nothing", ""));
        assert_eq!(
            gist(&json!({"query": "é".repeat(200)})).chars().count(),
            121
        );
    }

    #[test]
    fn what_it_is_called_with_is_read_as_it_is_written() {
        assert_eq!(whole(&json!({"command": "a\nb", "timeout": 1})), "a\nb");
        // What it does not say is said beside it.
        let left = rest(
            &json!({"command": "a", "description": "d", "dangerouslyDisableSandbox": true}),
            &[],
        );
        assert!(left.contains("dangerouslyDisableSandbox") && !left.contains("\"command\""));
        assert_eq!(rest(&json!({"command": "a"}), &[]), "");
        assert!(rest(&json!({"file_path": "a", "old_string": "x", "new_string": "y", "replace_all": true}), &[]).contains("replace_all"));
        assert_eq!(rest(&json!({"n": 1}), &[]), "");
        assert_eq!(
            path(&json!({"file_path": "/etc/hosts"})),
            Some("/etc/hosts")
        );
        assert_eq!(whole(&json!({})), "");
        assert!(whole(&json!({"n": 1})).contains("\"n\": 1"));
        let edit = json!({"file_path": "a", "old_string": "x", "new_string": "y"});
        assert_eq!(change(&edit), Some(("x".into(), "y".into())));
        assert_eq!(
            change(&json!({"file_path": "a", "content": "z"})),
            Some((String::new(), "z".into()))
        );
        assert_eq!(change(&json!({"content": "z"})), None);
        assert_eq!(folded("abc"), ("abc", false));
        assert!(folded(&"é".repeat(FOLDED + 1)).1);
    }
}
