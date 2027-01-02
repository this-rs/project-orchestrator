//! The tools of Project Orchestrator itself: what they give are plans, tasks, notes, code. Each is a line that leads to it.

use icondata_core::Icon;
use leptos::prelude::*;
use serde_json::Value;

use super::files::{Pictures, beside_pictures, pictures};
use super::{Text, answered, known, said};
use crate::moment::Moment;
use crate::shell::Here;
use crate::talk::compact;
use crate::talk::transcript::Went;
use crate::ui::{Priority, RelativeTime, Written, icon, stands, things, words};
use crate::{tr, trn};

#[derive(Debug, Clone, PartialEq)]
pub struct Ours {
    /// What it is about, as the graph names it.
    pub kind: &'static str,
    /// What it does with it: `list`, `create`. Empty: its name says it all.
    pub action: String,
}

/// The name of each tool, and what it is about.
const TOOLS: [(&str, &str); 26] = [
    ("project", "project"),
    ("plan", "plan"),
    ("task", "task"),
    ("step", "step"),
    ("decision", "decision"),
    ("constraint", "constraint"),
    ("release", "release"),
    ("milestone", "milestone"),
    ("commit", "commit"),
    ("note", "note"),
    ("workspace", "workspace"),
    ("workspace_milestone", "workspace_milestone"),
    ("resource", "resource"),
    ("component", "component"),
    ("chat", "chat_session"),
    ("feature_graph", "feature_graph"),
    ("code", "file"),
    ("admin", "admin"),
    ("skill", "skill"),
    ("analysis_profile", "analysis_profile"),
    ("protocol", "protocol"),
    ("reasoning", "reasoning"),
    ("persona", "persona"),
    ("trajectory", "trajectory"),
    ("episode", "episode"),
    ("document", "document"),
];

/// An agent looks at a scene that it wrote, before it gives it.
const LOOKS: &str = "look_at_scene";

/// The names under which this server lends its tools.
fn is_this_server(name: &str) -> bool {
    let name = name.replace('_', "-");
    name == "po" || name.ends_with("project-orchestrator") || name == "orchestrator"
}

/// What a list holds, by the name that the answer gives it.
pub(super) fn kind_in(list: &str) -> Option<&'static str> {
    let one = match list {
        "hits" | "items" | "results" | "nodes" => return None,
        "sessions" => "chat_session",
        "rfcs" => "note",
        "acceptance_criteria" => "criterion",
        "affected_files" | "files" | "callers" | "callees" | "dependents" | "imports"
        | "references" => "file",
        "functions" | "symbols" => "function",
        "structs" => "struct",
        "traits" => "trait",
        list => list.strip_suffix('s').unwrap_or(list),
    };
    let known = TOOLS.iter().map(|it| it.1);
    let more = ["function", "struct", "trait", "criterion", "event"];
    known.chain(more).find(|it| *it == one)
}

impl Ours {
    pub fn of(tool: &str, input: &Value) -> Option<Self> {
        let action = input.get("action").and_then(Value::as_str);
        let mut parts = tool.split("__");
        let name = match (parts.next(), parts.next(), parts.next()) {
            (Some("mcp"), Some(server), Some(name)) if is_this_server(server) => name,
            // Its own engine calls them by their name alone, and always for something to do.
            (Some(name), None, None) if action.is_some() => name,
            _ => return None,
        };
        let kind = TOOLS.iter().find(|it| it.0 == name)?.1;
        Some(Self {
            kind,
            action: action.unwrap_or_default().to_string(),
        })
    }

    /// `Task · list`: what it does is a word of the wire, that has no other.
    pub fn name(&self) -> String {
        if self.action == LOOKS {
            return tr!("front.scene.looks");
        }
        let kind = words::spelled(&things::kind_of(self.kind));
        match self.action.as_str() {
            "" => kind,
            action => format!("{kind} · {}", action.replace('_', " ")),
        }
    }

    /// Which one it is about: by its name, else by the start of its id.
    pub fn gist(&self, input: &Value, result: Option<&str>) -> String {
        if self.action == LOOKS {
            let scene = input.get("scene").cloned().unwrap_or_default();
            let read = scene.as_str().and_then(|it| serde_json::from_str(it).ok());
            return words::gist(said(&read.unwrap_or(scene), "title"));
        }
        const NAMES: [&str; 16] = [
            "title",
            "name",
            "query",
            "description",
            "content",
            "message",
            "rationale",
            "function",
            "symbol",
            "target",
            "file_path",
            "path",
            "slug",
            "project_slug",
            "workspace_slug",
            "status",
        ];
        let given = NAMES
            .into_iter()
            .map(|name| said(input, name))
            .find(|it| !it.is_empty());
        if let Some(given) = given {
            return words::gist(given);
        }
        let all = input.as_object().into_iter().flatten();
        let mut ids = all
            .filter(|(name, _)| name.ends_with("_id"))
            .filter_map(|it| it.1.as_str());
        // The one that was asked for by its number came with its name.
        let known = || {
            let said = compact::read(result?)?;
            let (it, _) = unwrapped(&said, self.kind);
            it.get("id")?;
            named(it).map(|name| words::gist(&name))
        };
        ids.next()
            .map(|id| known().unwrap_or_else(|| id.chars().take(8).collect()))
            .unwrap_or_default()
    }

    /// How many it gave.
    pub fn mark(&self, result: &str) -> Option<AnyView> {
        // A picture and what is said of it are no list.
        if !pictures(result).is_empty() {
            return None;
        }
        let said = compact::read(result)?;
        let List { all, total, .. } = list_of(&said, self.kind)?;
        let n = total.unwrap_or(all.len());
        let says = trn!(
            "chatA-tools.list.resultOne",
            "chatA-tools.list.resultMany",
            n
        );
        Some(view! { <span class="po-call-took">{says}</span> }.into_any())
    }

    pub fn whole(&self, input: &Value, result: Option<&str>, went: Went) -> AnyView {
        let with = serde_json::to_string_pretty(input).unwrap_or_default();
        let seen = result.map(pictures).unwrap_or_default();
        if !seen.is_empty() {
            let name = self.gist(input, None);
            let raw = beside_pictures(result.unwrap_or_default());
            return over(view! { <Pictures all=seen name=name /> }, with, raw);
        }
        let read = result.filter(|_| went == Went::Well);
        let read = read.and_then(compact::read);
        let drawn = read.as_ref().and_then(|it| drawn(it, self.kind));
        let Some(drawn) = drawn else {
            return view! {
                <p class="po-code-name">{tr!("chatA-tools.default.input")}</p><Text said=with kind="json" />
                {answered(result, went)}
            }
            .into_any();
        };
        over(
            drawn,
            with,
            serde_json::to_string_pretty(&read).unwrap_or_default(),
        )
    }
}

/// What is drawn is what one looks for. All of it is there, for whoever wants to be sure.
fn over(drawn: impl IntoView, with: String, raw: String) -> AnyView {
    let unfolded = RwSignal::new(false);
    view! {
        {drawn}
        <button type="button" class="po-link po-raw" aria-expanded=move || unfolded.get().to_string()
            on:click=move |_| unfolded.update(|it| *it = !*it)>{tr!("chatA-activity.card.rawPayload")}</button>
        <Show when=move || unfolded.get()>
            <p class="po-code-name">{tr!("chatA-tools.default.input")}</p><Text said=with.clone() kind="json" />
            <p class="po-code-name">{tr!("chatA-tools.default.result")}</p><Text said=raw.clone() kind="json" />
        </Show>
    }
    .into_any()
}

// ============================================================================
// What an answer holds
// ============================================================================

struct List<'a> {
    kind: &'static str,
    all: Vec<&'a Value>,
    /// All that there are, when these are only some.
    total: Option<usize>,
}

/// The things of a list, and how many there are of them when some were left out: they are counted in the place of the last.
fn things_of(it: &Value) -> Option<(Vec<&Value>, Option<usize>)> {
    let all = it.as_array()?;
    let more = all.last().and_then(compact::left_out);
    let all: Vec<&Value> = all.iter().take(all.len() - more.iter().count()).collect();
    let total = more.map(|more| all.len() + more);
    (!all.is_empty() && all.iter().all(|it| it.is_object())).then_some((all, total))
}

/// A list, by itself or under the only name that there is for one.
fn list_of<'a>(said: &'a Value, kind: &'static str) -> Option<List<'a>> {
    if let Some((all, total)) = things_of(said) {
        return Some(List { kind, all, total });
    }
    let fields = said.as_object()?;
    // One that has a name of its own is a thing, whatever it holds; so is one beside which others are given.
    let is_a_thing = |name: &str| fields.contains_key(name);
    if ["id", "title", "name"].into_iter().any(is_a_thing) || unwrapped(said, kind).0 != said {
        return None;
    }
    let mut lists = fields
        .iter()
        .filter_map(|(name, it)| Some((name, things_of(it)?)));
    let (name, (all, counted)) = lists.next()?;
    if lists.next().is_some() {
        return None;
    }
    let total = ["total", "total_count", "count"].into_iter();
    let total = total.filter_map(|it| fields.get(it)?.as_u64()).next();
    Some(List {
        kind: kind_in(name).unwrap_or(kind),
        all,
        total: total.map(|it| it as usize).or(counted),
    })
}

/// `{ "note": {…}, "score": 0.8 }`: what is looked at is the note.
pub(super) fn unwrapped<'a>(it: &'a Value, kind: &'static str) -> (&'a Value, &'static str) {
    let Some(fields) = it.as_object().filter(|it| !it.contains_key("id")) else {
        return (it, kind);
    };
    let inside = fields.iter().find_map(|(name, it)| {
        let known = TOOLS
            .iter()
            .find(|known| known.1 == name || known.0 == name)?;
        // What a search of the code gives is a file, and it calls it a document.
        let is_code = it.get("path").is_some() && it.get("language").is_some();
        let kind = if is_code { "file" } else { known.1 };
        it.get("id").map(|_| (it, kind))
    });
    inside.unwrap_or((it, kind))
}

/// What it is called: a title, or what it begins with.
pub(super) fn named(it: &Value) -> Option<String> {
    let names = [
        "title",
        "name",
        "label",
        "symbol",
        "function",
        "message",
        "description",
        "content",
        "chosen_option",
    ];
    let path = || {
        let path = ["path", "file_path", "file", "id"]
            .into_iter()
            .map(|name| said(it, name));
        path.into_iter()
            .find(|it| !it.is_empty())
            .map(str::to_string)
    };
    let mut names = names
        .into_iter()
        .filter_map(|name| words::title(said(it, name)));
    names.next().or_else(path)
}

/// Where it leads: a file by its path, anything else by its id.
fn leads(here: Here, kind: &'static str, it: &Value) -> Option<String> {
    let path = path_of(it);
    let id = match (kind, path) {
        ("file" | "function" | "struct" | "trait", Some(path)) => {
            return here.leads_to("file", path).get_untracked();
        }
        ("project", _) => Some(said(it, "slug")).filter(|it| !it.is_empty())?,
        _ => ["id", "session_id"]
            .into_iter()
            .map(|name| said(it, name))
            .find(|it| !it.is_empty())?,
    };
    here.leads_to(kind, id).get_untracked()
}

/// How far something is, when it is said: `3/7`.
fn far(it: &Value) -> Option<String> {
    let number = |names: [&str; 3]| names.iter().find_map(|name| it.get(name)?.as_u64());
    let done = number(["completed", "completed_tasks", "completed_steps"])?;
    let all = number(["total", "total_tasks", "total_steps"]).filter(|all| *all > 0)?;
    Some(format!("{done}/{all}"))
}

fn facts(kind: &'static str, it: &Value) -> AnyView {
    let priority = it
        .get("priority")
        .and_then(Value::as_i64)
        .map(|it| it as i32);
    let number = |name: &str| it.get(name).and_then(Value::as_u64);
    let kinds = [
        "note_type",
        "constraint_type",
        "language",
        "file_type",
        "importance",
        "severity",
    ];
    let kinds = kinds
        .into_iter()
        .map(|name| said(it, name))
        .filter(|it| !it.is_empty());
    let kinds = kinds
        .map(|it| view! { <span>{it.replace('_', " ")}</span> })
        .collect_view();
    let line = number("line")
        .or(number("line_start"))
        .or(number("start_line"));
    let when = ["updated_at", "created_at"]
        .into_iter()
        .map(|name| said(it, name));
    let when = when
        .into_iter()
        .filter_map(|it| it.parse::<chrono::DateTime<chrono::Utc>>().ok())
        .next();
    // What is far in the future is no moment: it is not one that somebody wrote.
    let when = when
        .map(|it| it.timestamp_millis())
        .filter(|it| (*it as f64) < Moment::now().ms + 86_400_000.0);
    view! {
        {it.get("status").and_then(Value::as_str).map(|it| stands(kind, it))}
        {priority.map(|it| view! { <Priority of=Some(it) /> })}
        {kinds}
        {far(it).map(|it| view! { <span>{it}</span> })}
        {line.map(|n| view! { <span>":"{n}</span> })}
        {when.map(|ms| view! { <RelativeTime ms=ms /> })}
    }
    .into_any()
}

fn path_of(it: &Value) -> Option<&str> {
    let names = ["path", "file_path", "file"].into_iter();
    names.map(|name| said(it, name)).find(|it| !it.is_empty())
}

/// The folder that all of these are in: it is not said for each.
pub(super) fn folder<'a>(all: impl IntoIterator<Item = &'a Value>, kind: &'static str) -> String {
    let all = all.into_iter();
    known::folder_of(all.filter_map(|it| path_of(unwrapped(it, kind).0)))
}

/// One line. `root`: the folder that need not be said. `more`: what is said of it that it does not say itself.
pub(super) fn row_with(
    here: Here,
    kind: &'static str,
    it: &Value,
    root: &str,
    more: AnyView,
) -> Option<AnyView> {
    let around = it;
    let (it, kind) = unwrapped(it, kind);
    let name = named(it)?;
    // What has only a path for a name is a file, whatever the list is called.
    let is_a_file = kind.is_empty() && path_of(it).is_some_and(|path| path == name);
    let kind = if is_a_file { "file" } else { kind };
    let drawing: Icon = things::drawing_of(kind);
    // A file by its name, and then where it is.
    let (name, folder) = match path_of(it).filter(|path| *path == name) {
        Some(path) => match path.rsplit_once('/') {
            Some((folder, name)) => (name.to_string(), Some(folder.to_string())),
            None => (name, None),
        },
        None => (name, None),
    };
    let folder = folder.and_then(|it| {
        let short = it.strip_prefix(root).unwrap_or(&it).trim_start_matches('/');
        let short = short.to_string();
        (!short.is_empty())
            .then(|| view! { <span class="po-ours-place" dir="ltr" title=it>{short}</span> })
    });
    let says = ["context", "docstrings", "docstring", "reasoning"].into_iter();
    let says = says.filter_map(|name| words::title(said(it, name))).next();
    let says = says.map(|it| view! { <span class="po-ours-gist">{words::gist(&it)}</span> });
    let beside = around.get("progress").filter(|_| !std::ptr::eq(around, it));
    let beside = beside.and_then(far).map(|it| view! { <span>{it}</span> });
    let name = match leads(here, kind, it) {
        Some(to) => view! { <a href=to><bdi>{name}</bdi></a> }.into_any(),
        None => view! { <bdi>{name}</bdi> }.into_any(),
    };
    Some(
        view! { <li>{icon(drawing)}<span>{name}<small>{more}{facts(kind, it)}{beside}{folder}{says}</small></span></li> }
            .into_any(),
    )
}

fn rows(here: Here, List { kind, all, total }: List) -> AnyView {
    const MOST: usize = 20;
    let many = total.unwrap_or(all.len());
    let drawn: Vec<Value> = all
        .into_iter()
        .filter(|it| named(unwrapped(it, kind).0).is_some())
        .cloned()
        .collect();
    let missing = many.saturating_sub(drawn.len());
    let root = folder(&drawn, kind);
    known::several(drawn, missing, MOST, move |it| {
        row_with(here, kind, &it, &root, ().into_any()).unwrap_or_else(|| ().into_any())
    })
}

/// One thing: what it is called, how it stands, what it says, and those that it holds.
fn card(here: Here, kind: &'static str, it: &Value) -> Option<AnyView> {
    let around = it;
    let (it, kind) = unwrapped(it, kind);
    let name = named(it)?;
    let text = ["description", "content", "rationale", "body", "prompt"].into_iter();
    let text = text.map(|name| said(it, name)).find(|it| !it.is_empty());
    let text = text
        .map(|it| words::body(compact::shortened(it)))
        .filter(|text| !text.is_empty() && words::title(text).as_ref() != Some(&name));
    let text = text.map(|text| {
        let text = Signal::stored(text.to_string());
        view! { <div class="po-ours-says"><Written text=text /></div> }
    });
    let head = match leads(here, kind, it) {
        Some(to) => view! { <a href=to><bdi>{name}</bdi></a> }.into_any(),
        None => view! { <bdi>{name}</bdi> }.into_any(),
    };
    // Those that it holds, and those that are given beside it: the tasks of a plan.
    let beside = (!std::ptr::eq(around, it)).then_some(around);
    let fields = [Some(it), beside].into_iter().flatten();
    let fields = fields.filter_map(Value::as_object).flatten();
    let lists = fields.filter_map(|(name, it)| {
        let (all, total) = things_of(it)?;
        let of = kind_in(name)?;
        Some(view! {
            <h4>{things::kinds_of(of).unwrap_or_else(|| words::spelled(name))}<span>{total.unwrap_or(all.len())}</span></h4>
            {rows(here, List { kind: of, all, total })}
        })
    });
    let lists = lists.collect_view();
    Some(
        view! {
            <section class="po-ours-one">
                <p>{icon(things::drawing_of(kind))}<b>{head}</b><small>{facts(kind, it)}</small></p>
                {text}{lists}
            </section>
        }
        .into_any(),
    )
}

/// `{ "completed": 3, "total": 7 }`: how far it is.
fn progress(it: &Value) -> Option<AnyView> {
    let number = |names: &[&str]| names.iter().find_map(|name| it.get(name)?.as_f64());
    let done = number(&["completed", "completed_tasks", "completed_steps", "done"])?;
    let all = number(&["total", "total_tasks", "total_steps"])?;
    let share = if all > 0.0 { done / all * 100.0 } else { 0.0 };
    Some(view! {
        <p class="po-todos-far"><span style=format!("--po-share: {share:.0}%")></span><b>{done}"/"{all}</b></p>
    }.into_any())
}

fn drawn(said: &Value, kind: &'static str) -> Option<AnyView> {
    let here = Here::using();
    if let Some(it) = known::drawn(here, said) {
        return Some(it);
    }
    if let Some(list) = list_of(said, kind) {
        return Some(rows(here, list));
    }
    let is_one = said.as_object().is_some_and(|it| {
        it.contains_key("id") || it.contains_key("title") || unwrapped(said, kind).0 != said
    });
    if is_one {
        return card(here, kind, said);
    }
    progress(said).or_else(|| known::any(here, said))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_tool_of_this_server_is_known_under_all_its_names() {
        let list = json!({"action": "list"});
        for tool in [
            "mcp__project-orchestrator__task",
            "mcp__po__task",
            "task",
            "mcp__remote_project_orchestrator__task",
        ] {
            let it = Ours::of(tool, &list).unwrap_or_else(|| panic!("{tool}"));
            assert_eq!((it.kind, it.action.as_str()), ("task", "list"));
        }
        // That of another server, one without anything to do, and one that nobody knows.
        assert_eq!(Ours::of("mcp__jira__task", &list), None);
        assert_eq!(Ours::of("task", &json!({"prompt": "x"})), None);
        assert_eq!(Ours::of("mcp__po__weather", &list), None);
        let chat = Ours::of("mcp__po__chat", &json!({"action": "list_sessions"})).unwrap();
        assert_eq!(chat.kind, "chat_session");
    }

    #[test]
    fn what_it_is_about_is_a_name_before_it_is_a_number() {
        let it = Ours {
            kind: "task",
            action: "update".into(),
        };
        let id = "0f3c2a10-0000-4000-8000-000000000000";
        assert_eq!(
            it.gist(
                &json!({"action": "update", "task_id": id, "title": "**Porter**\nx"}),
                None
            ),
            "Porter x"
        );
        assert_eq!(
            it.gist(&json!({"action": "get", "task_id": id}), None),
            "0f3c2a10"
        );
        let said = Some("steps: []\ntask:\n  id: 0f3c2a10\n  title: Porter le chat");
        assert_eq!(
            it.gist(&json!({"action": "get", "task_id": id}), said),
            "Porter le chat"
        );
        assert_eq!(it.gist(&json!({"action": "get_next"}), None), "");
    }

    #[test]
    fn a_list_is_found_under_its_name_and_a_thing_is_not_a_list() {
        let said = json!({"items": [{"id": "1"}, {"id": "2"}], "total": 12, "limit": 2});
        let list = list_of(&said, "plan").unwrap();
        assert_eq!(
            (list.kind, list.all.len(), list.total),
            ("plan", 2, Some(12))
        );
        let said = json!({"decisions": [{"id": "1"}]});
        assert_eq!(list_of(&said, "task").unwrap().kind, "decision");
        let plan = json!({"id": "1", "title": "Un", "tasks": [{"id": "2"}]});
        assert!(list_of(&plan, "plan").is_none());
        assert!(list_of(&json!({"items": []}), "plan").is_none());
        assert!(list_of(&json!([1, 2]), "plan").is_none());
        // A plan with its tasks beside it is a plan. What was left out is counted.
        let plan = json!({"plan": {"id": "1", "title": "Un"}, "tasks": [{"id": "2"}]});
        assert!(list_of(&plan, "plan").is_none());
        let some = json!([{"id": "1"}, "… [12 more items elided — artefact ab, 90 lines]"]);
        let list = list_of(&some, "plan").unwrap();
        assert_eq!((list.all.len(), list.total), (1, Some(13)));
        let hit = json!({"note": {"id": "3", "content": "# Un\ndeux"}, "score": 0.5});
        let (note, kind) = unwrapped(&hit, "task");
        assert_eq!((named(note).as_deref(), kind), (Some("Un"), "note"));
    }
}
