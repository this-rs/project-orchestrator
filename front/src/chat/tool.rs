//! A call drawn as what it is: a command is a terminal, a change shows its two sides, a search what it found and where.
//!
//! The same tool has several names: that of each engine, and that of the server that lends it. What is not known is shown
//! as it was called and as it answered.

mod files;
mod known;
mod ours;
mod search;
mod shell;
mod tasks;
mod web;
pub mod whole;

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use serde_json::Value;

use self::whole::Middle;
use super::call as named;
use crate::talk::transcript::{Call, Went};
use crate::talk::{code, compact};
use crate::ui::things;
use crate::{tr, trn};

pub use ours::Ours;

#[derive(Debug, Clone, PartialEq)]
pub enum Tool {
    Shell,
    Read,
    Write,
    Edit,
    /// A difference, written by the one who calls.
    Patch,
    Glob,
    Grep,
    Fetch,
    Web,
    Tasks,
    Agent,
    /// One of Project Orchestrator: it speaks of plans, of tasks, of notes.
    Ours(Ours),
    Other,
}

fn said<'a>(input: &'a Value, name: &str) -> &'a str {
    let said = input.get(name).and_then(Value::as_str);
    said.map(str::trim).unwrap_or_default()
}

/// Which one it is. A tool that bears the name of another, and is called otherwise, is not that one.
pub fn tool_of(call: &Call) -> Tool {
    let (input, name) = (&call.input, call.tool.as_str());
    // This server lends the tools of the engine under their own names.
    let bare = name.strip_prefix("mcp__nexus__").unwrap_or(name);
    let known = bare.replace(['_', '-'], "").to_ascii_lowercase();
    let has = |name: &str| input.get(name).is_some_and(Value::is_string);
    let of_a_file = named::path(input).is_some();
    let tool = match known.as_str() {
        "bash" | "shell" | "localshell" | "execcommand" | "runterminalcmd" | "powershell" => {
            named::command(input).map(|_| Tool::Shell)
        }
        "read" | "readfile" | "view" | "notebookread" => of_a_file.then_some(Tool::Read),
        "write" | "writefile" | "createfile" => {
            (of_a_file && has("content")).then_some(Tool::Write)
        }
        "edit" | "multiedit" | "strreplace" | "strreplaceeditor" | "notebookedit" => {
            (!files::changes(input).is_empty()).then_some(Tool::Edit)
        }
        "applypatch" => files::patch(input).map(|_| Tool::Patch),
        "glob" | "listfiles" => has("pattern").then_some(Tool::Glob),
        "grep" | "searchfiles" => has("pattern").then_some(Tool::Grep),
        "webfetch" | "fetch" => has("url").then_some(Tool::Fetch),
        "websearch" => has("query").then_some(Tool::Web),
        "todowrite" | "updateplan" => (!tasks::all(input).is_empty()).then_some(Tool::Tasks),
        "agent" | "task" => has("prompt").then_some(Tool::Agent),
        _ => None,
    };
    let ours = || Ours::of(name, input).map(Tool::Ours);
    let by_what_it_does = || match call.category.as_deref() {
        Some("command") => named::command(input).map(|_| Tool::Shell),
        Some("edit") => (!files::changes(input).is_empty()).then_some(Tool::Edit),
        _ => None,
    };
    tool.or_else(ours)
        .or_else(by_what_it_does)
        .unwrap_or(Tool::Other)
}

/// What a call does, in a few words, for whoever only follows from afar: its name, and what tells it from another.
pub fn does(tool: &str, input: &Value) -> String {
    let call = Call {
        tool: tool.to_string(),
        input: input.clone(),
        ..Call::default()
    };
    let tool = tool_of(&call);
    let gist = tool.gist(&call);
    match gist.trim() {
        "" => tool.name(&call),
        gist => format!("{} · {gist}", tool.name(&call)),
    }
}

impl Tool {
    /// The place of its drawing, in the colour of what it does: what runs, what changes, what leaves the machine.
    pub fn class(&self) -> &'static str {
        match self {
            Self::Shell => "po-call-icon po-call-icon--runs",
            Self::Write | Self::Edit | Self::Patch => "po-call-icon po-call-icon--changes",
            Self::Fetch | Self::Web => "po-call-icon po-call-icon--away",
            Self::Ours(_) | Self::Agent => "po-call-icon po-call-icon--ours",
            _ => "po-call-icon",
        }
    }

    pub fn icon(&self) -> Icon {
        match self {
            Self::Shell => lu::LuTerminal,
            Self::Read => lu::LuFileText,
            Self::Write => lu::LuFilePlus,
            Self::Edit | Self::Patch => lu::LuFilePenLine,
            Self::Glob => lu::LuFolderSearch,
            Self::Grep => lu::LuTextSearch,
            Self::Fetch => lu::LuGlobe,
            Self::Web => lu::LuSearch,
            Self::Tasks => lu::LuListTodo,
            Self::Agent => lu::LuBot,
            Self::Ours(it) => things::drawing_of(it.kind),
            Self::Other => lu::LuWrench,
        }
    }

    /// The drawing of a call. One that is only named, because nobody said what it was called with, has that of its name.
    pub fn drawing(&self, call: &Call) -> Icon {
        let name: String = call
            .tool
            .chars()
            .filter(|it| it.is_alphanumeric())
            .collect();
        let known = match (self, name.to_ascii_lowercase().as_str()) {
            (Self::Other, _) if !call.input.is_null() => return self.icon(),
            (Self::Other, "bash" | "shell") => Self::Shell,
            (Self::Other, "read") => Self::Read,
            (Self::Other, "write") => Self::Write,
            (Self::Other, "edit" | "multiedit" | "notebookedit") => Self::Edit,
            (Self::Other, "glob") => Self::Glob,
            (Self::Other, "grep") => Self::Grep,
            (Self::Other, "webfetch") => Self::Fetch,
            (Self::Other, "websearch") => Self::Web,
            (Self::Other, "todowrite") => Self::Tasks,
            (Self::Other, "agent" | "task") => Self::Agent,
            _ => return self.icon(),
        };
        known.icon()
    }

    /// What it is called, where its drawing does not say it all: in a group, for whoever does not see.
    pub fn name(&self, call: &Call) -> String {
        match self {
            Self::Shell => "Bash".into(),
            Self::Read => "Read".into(),
            Self::Write => "Write".into(),
            Self::Edit | Self::Patch => "Edit".into(),
            Self::Glob => "Glob".into(),
            Self::Grep => "Grep".into(),
            Self::Fetch => "WebFetch".into(),
            Self::Web => "WebSearch".into(),
            Self::Tasks => "Todo".into(),
            Self::Agent => tr!("chatA-activity.agent.subAgent"),
            Self::Ours(it) => it.name(),
            Self::Other => named::name(&call.tool, &call.input),
        }
    }

    /// What this call is about, in one line.
    pub fn gist(&self, call: &Call) -> String {
        let input = &call.input;
        match self {
            Self::Shell => named::gist(input),
            Self::Read => format!("{}{}", files::name(input), files::range(input)),
            Self::Write | Self::Edit => files::name(input),
            Self::Patch => files::patched(input),
            Self::Glob => said(input, "pattern").to_string(),
            Self::Grep => search::gist(input),
            Self::Fetch => web::short(said(input, "url")),
            Self::Web => said(input, "query").to_string(),
            Self::Tasks => tasks::gist(input),
            Self::Agent => {
                let what = named::gist(input);
                match said(input, "subagent_type") {
                    "" => what,
                    kind => format!("{what} — {kind}"),
                }
            }
            Self::Ours(it) => it.gist(input, call.result.as_deref()),
            Self::Other => named::gist(input),
        }
    }

    /// What came of it, when it is worth a word before one unfolds it.
    pub fn mark(&self, call: &Call) -> Option<AnyView> {
        let input = &call.input;
        match self {
            Self::Shell => {
                let code = shell::code(call.result.as_deref()?, call.went == Went::Wrong)?;
                (code != 0).then(|| {
                    view! { <span class="po-tag-s po-tag-s--bad">"exit "{code}</span> }.into_any()
                })
            }
            Self::Edit | Self::Patch => {
                let (added, removed) = match self {
                    Self::Patch => files::count_patch(&files::patch(input)?),
                    _ => files::count(&files::changes(input)),
                };
                Some(view! {
                    <span class="po-count-diff">
                        {(added > 0).then(|| view! { <b>"+"{added}</b> })}{(removed > 0).then(|| view! { <i>"−"{removed}</i> })}
                    </span>
                }.into_any())
            }
            Self::Write => {
                let lines = said(input, "content").lines().count();
                Some(view! { <span class="po-count-diff"><b>"+"{lines}</b></span> }.into_any())
            }
            Self::Ours(it) => it.mark(call.result.as_deref()?),
            _ => None,
        }
    }

    /// All of it.
    /// What comes after what was called inside: the answer of the one that called.
    pub fn end(&self, call: &Call) -> Option<AnyView> {
        let result = call.result.as_deref();
        (*self == Self::Agent).then(|| tasks::answer(result, call.went))
    }

    pub fn whole(&self, call: &Call) -> AnyView {
        let (input, result) = (&call.input, call.result.as_deref());
        match self {
            Self::Shell => shell::drawn(input, result, call.went),
            Self::Read => files::read(input, result, call.went),
            Self::Write => files::written(input, result, call.went),
            Self::Edit => files::edited(input, result, call.went),
            Self::Patch => files::patched_with(input, result, call.went),
            Self::Glob => search::files(input, result, call.went),
            Self::Grep => search::lines(input, result, call.went),
            Self::Fetch => web::page(input, result, call.went),
            Self::Web => web::found(input, result, call.went),
            Self::Tasks => tasks::drawn(input),
            Self::Agent => tasks::asked(input),
            Self::Ours(it) => it.whole(input, result, call.went),
            Self::Other => as_it_is(input, result, call.went),
        }
    }
}

/// What one is not told how to draw: what it was called with, and what it gave.
fn as_it_is(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let with = named::whole(input);
    let pictures = result.map(files::pictures).unwrap_or_default();
    let gave = match pictures.is_empty() {
        true => answered(result, went),
        false => {
            let said = files::beside_pictures(result.unwrap_or_default());
            let said = Some(said).filter(|it| !it.trim().is_empty());
            let name = named::gist(input);
            view! {
                {said.map(|it| view! { <Text said=it kind="" /> })}
                <files::Pictures all=pictures name=name />
            }
            .into_any()
        }
    };
    view! {
        {(!with.is_empty()).then(|| view! {
            <p class="po-code-name">{tr!("chatA-tools.default.input")}</p><Text said=with kind="json" />
        })}
        {gave}
    }
    .into_any()
}

/// What it gave, without what the engine wrote around it for the model.
fn alone(result: &str) -> &str {
    let mut said = result.trim_end();
    while let Some(at) = said
        .strip_suffix("</system-reminder>")
        .and_then(|it| it.rfind("<system-reminder>"))
    {
        said = said[..at].trim_end();
    }
    let inside = said.trim_start().strip_prefix("<tool_use_error>");
    let inside = inside.and_then(|it| it.strip_suffix("</tool_use_error>"));
    let said = inside.unwrap_or(said);
    if said.trim().is_empty() { "" } else { said }
}

/// What it gave, as a machine writes it.
fn answered(result: Option<&str>, went: Went) -> AnyView {
    let result = result.map(alone).filter(|it| !it.is_empty());
    let Some(result) = result else {
        return match went {
            Went::Runs => view! {
                <p class="po-tool-wait"><i class="po-dot po-dot--works"></i>{tr!("chatA-tools.bash.running")}</p>
            }
            .into_any(),
            Went::Cut => view! { <p class="po-tool-wait">{tr!("siteChat.toolCall.cancelled")}</p> }.into_any(),
            _ => ().into_any(),
        };
    };
    let wrong = went == Went::Wrong;
    let name = match wrong {
        true => tr!("chatA-tools.default.error"),
        false => tr!("chatA-tools.default.result"),
    };
    // What is said on one line, in JSON, is read on several.
    let value = serde_json::from_str::<Value>(result).ok();
    let value = value.filter(|it| it.is_object() || it.is_array());
    let (said, kind) = match value.and_then(|it| serde_json::to_string_pretty(&it).ok()) {
        Some(said) => (said, "json"),
        None => (result.to_string(), ""),
    };
    view! { <p class="po-code-name">{name}</p><Text said=said kind=kind wrong=wrong /> }.into_any()
}

/// A text of a machine. A long one is not drawn whole before one asks.
#[component]
pub fn Text(
    #[prop(into)] said: String,
    /// The language that it is written in.
    #[prop(optional, into)]
    kind: String,
    #[prop(optional)] wrong: bool,
) -> impl IntoView {
    if let Some((start, (_, bytes), end)) = compact::cut(&said) {
        let part =
            |said: &str| view! { <Text said=said kind=kind.clone() wrong=wrong /> }.into_any();
        return view! {
            {part(start)}<Middle bytes=bytes />{part(end)}
        }
        .into_any();
    }
    let asked = use_context::<whole::Whole>().is_some_and(whole::Whole::is_read);
    let whole = RwSignal::new(asked);
    let more = said.chars().count().saturating_sub(named::FOLDED);
    let said = StoredValue::new(said);
    let drawn = move || {
        said.with_value(|said| match whole.get() {
            true => code::html(&kind, said),
            false => code::html(&kind, named::folded(said).0),
        })
    };
    view! {
        <pre class="po-code" class:po-code--wrong=wrong tabindex="0" dir="ltr" inner_html=drawn></pre>
        <Show when=move || { more > 0 }>
            <button type="button" class="po-link" on:click=move |_| whole.update(|it| *it = !*it)>
                {move || if whole.get() { tr!("chatA-tools.bash.showLess") } else { tr!("chatA-tools.bash.showMore", count = more) }}
            </button>
        </Show>
    }
    .into_any()
}

/// So many of a long list, and how many are not said. `None`: they are all there.
fn first<T>(all: &[T], most: usize) -> (&[T], usize) {
    let (first, rest) = all.split_at(all.len().min(most));
    (first, rest.len())
}

fn more_lines(n: usize) -> Option<impl IntoView> {
    (n > 0).then(|| {
        let says = trn!(
            "siteChat.toolRender.moreLines.one",
            "siteChat.toolRender.moreLines.other",
            n
        );
        view! { <p class="po-tool-more">{says}</p> }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub fn call(tool: &str, input: Value) -> Call {
        Call {
            tool: tool.to_string(),
            input,
            ..Call::default()
        }
    }

    #[test]
    fn what_is_written_for_the_model_is_not_what_it_gave() {
        assert_eq!(alone("<tool_use_error>No.</tool_use_error>\n"), "No.");
        assert_eq!(
            alone("a\n\n<system-reminder>\nx\n</system-reminder>\n"),
            "a"
        );
        assert_eq!(alone("  <system-reminder>x</system-reminder>"), "");
        assert_eq!(alone("  a <b>"), "  a <b>");
    }

    #[test]
    fn a_tool_is_known_by_its_name_and_by_how_it_is_called() {
        let file = json!({"file_path": "/a/b.rs"});
        for (tool, input, is) in [
            ("Bash", json!({"command": "ls"}), Tool::Shell),
            (
                "shell",
                json!({"command": ["bash", "-lc", "ls"]}),
                Tool::Shell,
            ),
            ("mcp__nexus__Bash", json!({"command": "ls"}), Tool::Shell),
            ("Bash", json!({"text": "ls"}), Tool::Other),
            ("Read", file.clone(), Tool::Read),
            ("read_file", json!({"path": "a"}), Tool::Read),
            ("mcp__other__Read", file, Tool::Other),
            (
                "Edit",
                json!({"file_path": "a", "old_string": "x", "new_string": "y"}),
                Tool::Edit,
            ),
            (
                "apply_patch",
                json!({"patch": "*** Begin Patch\n"}),
                Tool::Patch,
            ),
            ("Grep", json!({"pattern": "fn"}), Tool::Grep),
            ("web_search", json!({"query": "this"}), Tool::Web),
            (
                "TodoWrite",
                json!({"todos": [{"content": "a", "status": "pending"}]}),
                Tool::Tasks,
            ),
            ("Task", json!({"prompt": "va"}), Tool::Agent),
            ("Task", json!({"id": "va"}), Tool::Other),
        ] {
            assert_eq!(tool_of(&call(tool, input)), is, "{tool}");
        }
    }
}
