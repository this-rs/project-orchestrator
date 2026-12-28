//! The answers of Project Orchestrator that are more than a list or a thing: who calls what, what a change touches, what waits
//! for what, what a question led to. Any other answer is laid out by its names: nobody reads a page of JSON for one number.

use std::collections::{HashMap, HashSet};

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use serde_json::{Map, Value};

use super::ours::{self, named};
use super::said;
use crate::shell::Here;
use crate::talk::compact;
use crate::ui::{Written, icon, stands, things, words};
use crate::{tr, trn};

/// So many of each are shown at first.
const SOME: usize = 8;
/// A graph of more things than this is no picture any more.
const DRAWN: usize = 30;
/// Deeper than this, what an answer holds is only in the answer itself.
const DEEPEST: usize = 2;

/// Some of them, then all of them when one asks.
pub(super) fn several<T: Clone + Send + Sync + 'static>(
    all: Vec<T>,
    // How many were not even given.
    missing: usize,
    most: usize,
    one: impl Fn(T) -> AnyView + Clone + Send + Sync + 'static,
) -> AnyView {
    let many = all.len();
    let is_open = RwSignal::new(false);
    let all = StoredValue::new(all);
    let shown = move || {
        let most = if is_open.get() { many } else { many.min(most) };
        all.with_value(|all| {
            let some = all[..most].iter().cloned();
            some.map(&one).collect_view()
        })
    };
    let more = move || {
        let left = match is_open.get() {
            true => 0,
            false => many.saturating_sub(most),
        };
        let says = |n: usize| {
            trn!(
                "siteChat.search.moreResults.one",
                "siteChat.search.moreResults.other",
                n
            )
        };
        let press = move |_| is_open.update(|it| *it = !*it);
        let button = (many > most).then(|| {
            let says = match left {
                0 => tr!("session.timeline.trace.detail.showLess"),
                left => says(left),
            };
            view! { <button type="button" class="po-link" on:click=press>{says}</button> }
        });
        let missing = (left == 0 && missing > 0).then(|| view! { <span>{says(missing)}</span> });
        (many > most || missing.is_some())
            .then(|| view! { <p class="po-tool-more">{button}{missing}</p> })
    };
    view! { <ul class="po-ours">{shown}</ul>{more} }.into_any()
}

fn part(title: String, count: usize, holds: AnyView) -> AnyView {
    (count > 0)
        .then(|| view! { <h4>{title}<span>{count}</span></h4>{holds} })
        .into_any()
}

fn line(drawing: Icon, name: AnyView, facts: AnyView) -> AnyView {
    view! { <li>{icon(drawing)}<span>{name}<small>{facts}</small></span></li> }.into_any()
}

fn texts(it: Option<&Value>) -> (Vec<String>, usize) {
    let all = it.and_then(Value::as_array);
    let all = all.map(Vec::as_slice).unwrap_or_default();
    let missing = all.last().and_then(compact::left_out);
    let all = &all[..all.len() - missing.iter().count()];
    let texts = all.iter().filter_map(Value::as_str).map(str::to_string);
    (texts.collect(), missing.unwrap_or(0))
}

fn objects(it: Option<&Value>) -> (Vec<Value>, usize) {
    let all = it.and_then(Value::as_array);
    let all = all.map(Vec::as_slice).unwrap_or_default();
    let missing = all.last().and_then(compact::left_out);
    let all = all.iter().filter(|it| it.is_object()).cloned();
    (all.collect(), missing.unwrap_or(0))
}

// ============================================================================
// Files
// ============================================================================

/// The folder that all these paths are in: it is not said for each.
pub(super) fn folder_of<'a>(mut paths: impl Iterator<Item = &'a str>) -> String {
    let folder = |path: &str| path.rsplit_once('/').map_or("", |it| it.0).to_string();
    let Some(mut common) = paths.next().map(folder) else {
        return String::new();
    };
    for path in paths {
        while !common.is_empty() && !path.starts_with(&format!("{common}/")) {
            common = folder(&common);
        }
    }
    common
}

#[derive(Clone, PartialEq, Default)]
struct Files {
    folder: String,
}

impl Files {
    fn of<'a>(paths: impl Iterator<Item = &'a str>) -> Self {
        let paths = paths.filter(|it| !it.is_empty());
        Self {
            folder: folder_of(paths),
        }
    }

    /// What tells it from the others: from the folder that they are all in.
    fn short<'a>(&self, path: &'a str) -> &'a str {
        let rest = path.strip_prefix(&self.folder);
        rest.map_or(path, |it| it.trim_start_matches('/'))
    }

    fn name(&self, here: Here, path: &str) -> AnyView {
        let short = self.short(path).to_string();
        let title = path.to_string();
        match here.leads_to("file", path).get_untracked() {
            Some(to) => {
                view! { <a href=to title=title dir="ltr"><bdi>{short}</bdi></a> }.into_any()
            }
            None => view! { <bdi title=title>{short}</bdi> }.into_any(),
        }
    }

    fn list(&self, here: Here, title: String, (all, missing): (Vec<String>, usize)) -> AnyView {
        let files = self.clone();
        let one = move |path: String| line(lu::LuFileCode, files.name(here, &path), ().into_any());
        part(title, all.len() + missing, several(all, missing, SOME, one))
    }
}

/// `src/a.rs:12`, where something is.
fn place(files: &Files, here: Here, path: &str, at: Option<u64>) -> AnyView {
    if path.is_empty() {
        return ().into_any();
    }
    let at = at.map(|it| format!(":{it}"));
    view! { <span class="po-ours-place">{files.name(here, path)}{at}</span> }.into_any()
}

fn number(it: &Value, names: &[&str]) -> Option<u64> {
    names.iter().find_map(|name| it.get(name)?.as_u64())
}

/// The line that it is at. `0`: nobody knows.
fn at_line(it: &Value) -> Option<u64> {
    number(it, &["line", "line_start"]).filter(|it| *it > 0)
}

// ============================================================================
// Who calls what
// ============================================================================

/// One that calls, or is called. Its file is known when it is one call away.
#[derive(Debug, Clone, PartialEq)]
struct Call {
    name: String,
    path: Option<String>,
}

/// The nearest first: those that are farther are only named.
fn calls(names: Option<&Value>, details: Option<&Value>) -> (Vec<Call>, usize) {
    let (near, _) = objects(details);
    let mut all: Vec<Call> = near
        .iter()
        .map(|it| Call {
            name: said(it, "name").to_string(),
            path: Some(said(it, "file_path").to_string()),
        })
        .collect();
    let (names, missing) = texts(names);
    let known: HashSet<String> = all.iter().map(|it| it.name.clone()).collect();
    let far = names.into_iter().filter(|it| !known.contains(it));
    all.extend(far.map(|name| Call { name, path: None }));
    (all, missing)
}

fn call_graph(here: Here, it: &Value) -> AnyView {
    let callers = calls(it.get("callers"), it.get("caller_details"));
    let callees = calls(it.get("callees"), it.get("callee_details"));
    let own = said(it, "file_path");
    let all = callers.0.iter().chain(&callees.0);
    let files = Files::of(all.filter_map(|it| it.path.as_deref()).chain(Some(own)));
    let side = |title: String, (all, missing): (Vec<Call>, usize), drawing: Icon| {
        let files = files.clone();
        let one = move |it: Call| {
            let far = it.path.is_none().then_some("po-ours-far");
            let place = place(&files, here, it.path.as_deref().unwrap_or_default(), None);
            let name = view! { <code class=far>{it.name}</code> }.into_any();
            line(drawing, name, place)
        };
        part(title, all.len() + missing, several(all, missing, SOME, one))
    };
    let name = said(it, "name").to_string();
    // Several have the same name: this is of one of them.
    let others = objects(it.get("defined_in")).0.len();
    let others = (others > 1).then(|| tr!("front.chat.known.sameName", count = others));
    let is_alone = callers.0.is_empty() && callees.0.is_empty();
    view! {
        <section class="po-ours-one">
            {(!name.is_empty()).then(|| view! {
                <p>{icon(lu::LuSquareFunction)}<b><code>{name}</code></b><small>{place(&files, here, own, at_line(it))}{others.map(|it| view! { <span>{it}</span> })}</small></p>
            })}
            {is_alone.then(|| view! { <p class="po-tool-wait">{tr!("chatA-tools.code.noCallGraph")}</p> })}
            {side(tr!("chatA-tools.code.calledBy"), callers, lu::LuCornerDownRight)}
            {side(tr!("chatA-tools.code.calls"), callees, lu::LuCornerRightDown)}
        </section>
    }
    .into_any()
}

// ============================================================================
// What a change touches
// ============================================================================

fn risk(level: &str) -> AnyView {
    if level.is_empty() {
        return ().into_any();
    }
    let word = match level {
        "critical" => tr!("front.chat.known.risk.critical"),
        "high" => tr!("front.chat.known.risk.high"),
        "medium" => tr!("front.chat.known.risk.medium"),
        "low" => tr!("front.chat.known.risk.low"),
        other => words::spelled(other),
    };
    let class = format!("po-status po-ours-risk po-ours-risk--{level}");
    view! { <span class=class>{word}</span> }.into_any()
}

fn impact(here: Here, it: &Value) -> AnyView {
    let target = ["target", "node", "name"]
        .into_iter()
        .map(|name| said(it, name))
        .find(|it| !it.is_empty())
        .unwrap_or_default();
    let direct = texts(it.get("directly_affected"));
    let mut far = texts(it.get("transitively_affected"));
    far.0.retain(|file| !direct.0.contains(file));
    let tests = texts(it.get("test_files_affected"));
    let all = direct.0.iter().chain(&far.0).chain(&tests.0);
    let files = Files::of(
        all.map(String::as_str)
            .chain(Some(target).filter(|it| it.contains('/'))),
    );
    let callers = number(it, &["caller_count"]);
    let callers =
        callers.map(|n| view! { <span>{tr!("chatA-tools.code.callersColon")}" "{n}</span> });
    // What it advises is to play the tests that it touches: they are named below.
    let says = ["summary", "suggestion"]
        .into_iter()
        .map(|name| said(it, name))
        .find(|it| !it.is_empty() && tests.0.is_empty());
    view! {
        <section class="po-ours-one">
            <p>{icon(lu::LuRadar)}<b>{files.name(here, target)}</b><small>{risk(said(it, "risk_level"))}{callers}</small></p>
            {says.map(|it| view! { <p class="po-low">{it.to_string()}</p> })}
            {files.list(here, tr!("front.chat.known.direct"), direct)}
            {files.list(here, tr!("front.chat.known.farther"), far)}
            {files.list(here, tr!("front.chat.known.tests"), tests)}
        </section>
    }
    .into_any()
}

// ============================================================================
// Files, and what is in them
// ============================================================================

fn imports(here: Here, it: &Value) -> AnyView {
    let paths = |name: &str| {
        let (all, missing) = objects(it.get(name));
        let all = all.iter().map(|it| said(it, "path").to_string());
        (all.collect::<Vec<_>>(), missing)
    };
    let (imports, by) = (paths("imports"), paths("imported_by"));
    let far = texts(it.get("impact_radius"));
    let all = imports.0.iter().chain(&by.0).chain(&far.0);
    let files = Files::of(all.map(String::as_str));
    view! {
        <section class="po-ours-one">
            {files.list(here, tr!("chatA-tools.code.imports"), imports)}
            {files.list(here, tr!("chatA-tools.code.importedBy"), by)}
            {files.list(here, tr!("front.chat.known.farther"), far)}
        </section>
    }
    .into_any()
}

/// Under which name an answer gives each kind of what a file holds.
fn holds(it: &Value) -> Vec<(String, Vec<(String, String)>, usize)> {
    let kinds = [
        ("functions", tr!("chatA-tools.code.cat.functions")),
        ("structs", tr!("chatA-tools.code.cat.structs")),
        ("enums", tr!("chatA-tools.code.cat.enums")),
        ("traits", tr!("chatA-tools.code.cat.traits")),
        ("impls", tr!("chatA-tools.code.cat.impls")),
        ("macros", tr!("chatA-tools.code.cat.macros")),
        ("constants", tr!("chatA-tools.code.cat.constants")),
        ("type_aliases", tr!("chatA-tools.code.cat.type_aliases")),
    ];
    let kind = |(name, title): (&str, String)| {
        let all = it.get(name)?.as_array()?;
        let missing = all.last().and_then(compact::left_out);
        let one = |it: &Value| {
            let name = it.as_str().unwrap_or_else(|| said(it, "name"));
            let line = at_line(it).map(|it| format!(":{it} "));
            let title = format!("{}{}", line.unwrap_or_default(), said(it, "signature"));
            (name.to_string(), title.trim().to_string())
        };
        let given = &all[..all.len() - missing.iter().count()];
        let named = given.iter().map(one).filter(|it| !it.0.is_empty());
        let named: Vec<_> = named.collect();
        (!named.is_empty()).then(|| (words::capital(&title), named, missing.unwrap_or(0)))
    };
    kinds.into_iter().filter_map(kind).collect()
}

fn symbols(here: Here, it: &Value) -> AnyView {
    const CHIPS: usize = 24;
    let path = said(it, "path");
    let kinds = holds(it);
    let is_empty = kinds.is_empty();
    let kind = |(title, all, missing): (String, Vec<(String, String)>, usize)| {
        let count = all.len() + missing;
        let one = |(name, title): (String, String)| {
            view! { <li><code title=title>{name}</code></li> }.into_any()
        };
        let chips = view! { <div class="po-ours-chips">{several(all, missing, CHIPS, one)}</div> };
        part(title, count, chips.into_any())
    };
    view! {
        <section class="po-ours-one">
            {(!path.is_empty()).then(|| view! { <p>{icon(lu::LuFileCode)}<b>{Files::of([path].into_iter()).name(here, path)}</b><small><span>{said(it, "language").to_string()}</span></small></p> })}
            {is_empty.then(|| view! { <p class="po-tool-wait">{tr!("chatA-tools.code.noSymbols")}</p> })}
            {kinds.into_iter().map(kind).collect_view()}
        </section>
    }
    .into_any()
}

/// The types of a trait, the traits of a type, its blocks.
fn blocks(here: Here, title: String, list: &Value) -> AnyView {
    let (all, missing) = objects(Some(list));
    let files = Files::of(all.iter().map(|it| said(it, "file_path")));
    let count = all.len() + missing;
    let one = move |it: Value| {
        let names = ["type_name", "name", "trait_name"];
        let name = names.into_iter().map(|name| said(&it, name));
        let name = name.into_iter().find(|it| !it.is_empty());
        // A block that is of no trait has no name.
        let name = name.unwrap_or("impl").to_string();
        let at = at_line(&it);
        let from = said(&it, "source").to_string();
        let methods = texts(it.get("methods")).0.join(", ");
        let facts = view! {
            {place(&files, here, said(&it, "file_path"), at)}
            {(!from.is_empty()).then(|| view! { <span>{from}</span> })}
            {(!methods.is_empty()).then(|| view! { <code>{methods}</code> })}
        };
        let name = view! { <code>{name}</code> }.into_any();
        line(lu::LuBraces, name, facts.into_any())
    };
    view! { <section class="po-ours-one">{part(title, count, several(all, missing, SOME, one))}</section> }
        .into_any()
}

/// Where a name is used, by file.
fn references(here: Here, list: &Value) -> AnyView {
    let (all, missing) = objects(Some(list));
    if all.is_empty() {
        return view! { <p class="po-tool-wait">{tr!("chatA-tools.code.noReferences")}</p> }
            .into_any();
    }
    let count = all.len() + missing;
    let path = |it: &Value| said(it, "file_path").to_string();
    let files = Files::of(all.iter().map(|it| said(it, "file_path")));
    let mut by: Vec<(String, Vec<(Option<u64>, String)>)> = Vec::new();
    for it in &all {
        let says = [said(it, "context"), said(it, "reference_type")];
        let says = says.into_iter().find(|it| !it.is_empty());
        let says = (at_line(it), says.unwrap_or_default().to_string());
        let path = path(it);
        match by.iter_mut().find(|one| one.0 == path) {
            Some((_, its)) => its.push(says),
            None => by.push((path, vec![says])),
        }
    }
    let one = move |(path, its): (String, Vec<(Option<u64>, String)>)| {
        let name = match path.is_empty() {
            true => view! { <bdi>{tr!("chatA-tools.code.unknownFile")}</bdi> }.into_any(),
            false => files.name(here, &path),
        };
        let uses = its.into_iter().map(|(at, says)| {
            let at = at.map(|it| view! { <b>":"{it}</b> });
            view! { <span class="po-ours-use">{at}<code>{says}</code></span> }
        });
        line(lu::LuFileCode, name, uses.collect_view().into_any())
    };
    let list = several(by, missing, SOME, one);
    view! { <section class="po-ours-one">{part(tr!("chatA-tools.code.references"), count, list)}</section> }
        .into_any()
}

/// A share of the most, as a bar.
fn bar(share: f64) -> AnyView {
    let style = format!("--po-share: {:.0}%", share.clamp(0.0, 1.0) * 100.0);
    view! { <i class="po-ours-bar" style=style></i> }.into_any()
}

fn architecture(here: Here, it: &Value) -> AnyView {
    let (languages, _) = objects(it.get("languages"));
    let languages = languages.iter().map(|it| {
        let files = number(it, &["file_count"]).unwrap_or(0);
        view! { <li><code>{said(it, "language").to_string()}": "{files}</code></li> }
    });
    let (keys, missing) = objects(it.get("key_files"));
    let files = Files::of(keys.iter().map(|it| said(it, "path")));
    let links = |it: &Value| {
        let of = |name: &str| number(it, &[name]).unwrap_or(0);
        of("imports") + of("dependents")
    };
    let mut keys: Vec<(String, u64)> = keys
        .iter()
        .map(|it| (said(it, "path").to_string(), links(it)))
        .collect();
    keys.sort_by_key(|it| std::cmp::Reverse(it.1));
    let most = keys.first().map_or(1, |it| it.1.max(1)) as f64;
    let count = keys.len() + missing;
    let file = move |(path, links): (String, u64)| {
        let facts = view! { {bar(links as f64 / most)}<span>{links}</span> };
        line(lu::LuFileCode, files.name(here, &path), facts.into_any())
    };
    let (parts, more) = objects(it.get("modules"));
    let parts_count = parts.len() + more;
    let of = |it: &Value| number(it, &["files"]).unwrap_or(0);
    let widest = parts.iter().map(of).max().unwrap_or(1).max(1) as f64;
    let module = move |it: Value| {
        let name = view! { <bdi>{said(&it, "path").to_string()}</bdi> }.into_any();
        let files = of(&it);
        let facts = view! { {bar(files as f64 / widest)}<span>{files}</span> };
        line(lu::LuFolder, name, facts.into_any())
    };
    view! {
        <section class="po-ours-one">
            <div class="po-ours-chips"><ul class="po-ours">{languages.collect_view()}</ul></div>
            {part(tr!("code.architectureTab.modules"), parts_count, several(parts, more, SOME, module))}
            {part(tr!("chatA-tools.code.mostConnected"), count, several(keys, missing, SOME, file))}
        </section>
    }
    .into_any()
}

// ============================================================================
// What waits for what
// ============================================================================

/// A task in what waits for what.
#[derive(Debug, Clone, PartialEq)]
struct Waits {
    it: Value,
    /// It waits for so many, and so many wait for it.
    for_many: usize,
    behind: usize,
    /// How many are one after the other before it.
    depth: usize,
}

/// `from` waits for `to`. Those that wait for nothing come first, then those that wait for them.
fn in_order(nodes: &[Value], edges: &[(String, String)]) -> Vec<Waits> {
    let known: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(n, it)| (said(it, "id"), n))
        .collect();
    let mut waits_for: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut behind = vec![0; nodes.len()];
    for (from, to) in edges {
        if let (Some(from), Some(to)) = (known.get(&**from), known.get(&**to)) {
            waits_for[*from].push(*to);
            behind[*to] += 1;
        }
    }
    let mut depth = vec![0; nodes.len()];
    // One that goes round is not followed for ever.
    for _ in 0..nodes.len() {
        let mut is_over = true;
        for n in 0..nodes.len() {
            let after = waits_for[n].iter().map(|to| depth[*to] + 1).max();
            let after = after.unwrap_or(0).min(nodes.len());
            if after > depth[n] {
                (depth[n], is_over) = (after, false);
            }
        }
        if is_over {
            break;
        }
    }
    let mut all: Vec<Waits> = nodes
        .iter()
        .enumerate()
        .map(|(n, it)| Waits {
            it: it.clone(),
            for_many: waits_for[n].len(),
            behind: behind[n],
            depth: depth[n],
        })
        .collect();
    all.sort_by_key(|it| it.depth);
    all
}

/// The same as a text that is drawn: from what is done first to what waits for it.
fn written(nodes: &[Value], edges: &[(String, String)]) -> String {
    const NAME: usize = 38;
    let ranks: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(n, it)| (said(it, "id"), n))
        .collect();
    let mut text = String::from("graph LR\n");
    for (n, it) in nodes.iter().enumerate() {
        let name = named(it).unwrap_or_else(|| n.to_string());
        let mut name: String = name.replace(['"', '`', '\n'], " ");
        if name.chars().count() > NAME {
            name = name.chars().take(NAME).collect::<String>() + "…";
        }
        let mark = match said(it, "status") {
            "completed" => "✓ ",
            "in_progress" => "▸ ",
            "failed" | "blocked" => "✕ ",
            _ => "",
        };
        text += &format!("  n{n}[\"{mark}{name}\"]\n");
    }
    for (from, to) in edges {
        if let (Some(from), Some(to)) = (ranks.get(&**from), ranks.get(&**to)) {
            text += &format!("  n{to} --> n{from}\n");
        }
    }
    text
}

fn dependencies(here: Here, it: &Value) -> AnyView {
    let (nodes, missing) = objects(it.get("nodes"));
    let (edges, _) = objects(it.get("edges"));
    let edges: Vec<(String, String)> = edges
        .iter()
        .map(|it| (said(it, "from").to_string(), said(it, "to").to_string()))
        .collect();
    let says = [
        trn!(
            "siteChat.progress.taskCount.one",
            "siteChat.progress.taskCount.other",
            nodes.len() + missing
        ),
        trn!(
            "siteChat.progress.dependencyCount.one",
            "siteChat.progress.dependencyCount.other",
            edges.len()
        ),
    ];
    let all = in_order(&nodes, &edges);
    // One after the other is a list, and nothing more is seen in its picture.
    let is_a_line = all.iter().all(|it| it.for_many < 2 && it.behind < 2);
    let is_drawn = !is_a_line && missing == 0 && nodes.len() <= DRAWN;
    let picture = is_drawn.then(|| {
        let text = format!("```mermaid\n{}```", written(&nodes, &edges));
        view! { <Written text=Signal::stored(text) /> }
    });
    let one = move |it: Waits| {
        let waits = trn!(
            "siteChat.progress.dependsOn.one",
            "siteChat.progress.dependsOn.other",
            it.for_many
        );
        let behind = trn!(
            "siteChat.progress.blocks.one",
            "siteChat.progress.blocks.other",
            it.behind
        );
        let more = view! {
            {(it.for_many > 0).then(|| view! { <span>{waits}</span> })}
            {(it.behind > 0).then(|| view! { <span>{behind}</span> })}
        };
        ours::row_with(here, "task", &it.it, "", more.into_any()).unwrap_or_else(|| ().into_any())
    };
    view! {
        <section class="po-ours-one">
            <p><small>{says.map(|it| view! { <span>{it}</span> }).collect_view()}</small></p>
            {picture}
            {several(all, missing, SOME, one)}
        </section>
    }
    .into_any()
}

/// Tasks that come one after the other.
fn path(here: Here, title: String, list: &Value) -> AnyView {
    let (all, missing) = objects(Some(list));
    let count = all.len() + missing;
    let all: Vec<(usize, Value)> = (1..).zip(all).collect();
    let one = move |(n, it): (usize, Value)| {
        let rank = view! { <span>{n}"."</span> }.into_any();
        ours::row_with(here, "task", &it, "", rank).unwrap_or_else(|| ().into_any())
    };
    view! { <section class="po-ours-one">{part(title, count, several(all, missing, SOME, one))}</section> }
        .into_any()
}

fn waves(here: Here, list: &Value) -> AnyView {
    let (all, _) = objects(Some(list));
    let wave = |(n, it): (usize, Value)| {
        let n = number(&it, &["wave_number"]).unwrap_or(n as u64);
        let (tasks, missing) = objects(it.get("tasks"));
        let one = move |it: Value| {
            ours::row_with(here, "task", &it, "", ().into_any()).unwrap_or_else(|| ().into_any())
        };
        let count = tasks.len() + missing;
        part(
            tr!("front.chat.known.wave", n = n),
            count,
            several(tasks, missing, SOME, one),
        )
    };
    let all = (1..).zip(all).map(wave).collect_view();
    view! { <section class="po-ours-one">{all}</section> }.into_any()
}

// ============================================================================
// What a question led to
// ============================================================================

fn thought(here: Here, it: &Value, depth: usize) -> AnyView {
    let kind = said(it, "entity_type").to_string();
    let id = said(it, "entity_id");
    let short = id.rsplit(['/', ':']).next().unwrap_or(id);
    let name = words::gist(
        [said(it, "label"), short]
            .into_iter()
            .find(|it| !it.is_empty())
            .unwrap_or_default(),
    );
    // A function is named with its file before it.
    let to = match &*kind {
        "function" | "struct" | "trait" => id.split_once("::").map(|it| ("file", it.0)),
        kind => Some((kind, id)),
    };
    let to = to.and_then(|(kind, id)| here.leads_to(kind, id).get_untracked());
    let name = match to {
        Some(to) => view! { <a href=to><bdi>{name}</bdi></a> }.into_any(),
        None => view! { <bdi>{name}</bdi> }.into_any(),
    };
    let share = it.get("relevance").and_then(Value::as_f64);
    let facts = view! {
        {share.map(|it| view! { {bar(it)}<span>{format!("{:.0} %", it * 100.0)}</span> })}
        <span>{said(it, "reasoning").to_string()}</span>
    };
    let (under, missing) = objects(it.get("children"));
    let count = under.len() + missing;
    let under = (count > 0).then(|| {
        let one = move |it: Value| thought(here, &it, depth + 1);
        // The first ones are open: what they led to is what one looks for.
        view! {
            <details open={depth < 1}><summary>{icon(lu::LuChevronRight)}{count}</summary>
                {several(under, missing, SOME, one)}</details>
        }
    });
    let drawing = things::drawing_of(&kind);
    view! { <li class="po-ours-thought">{icon(drawing)}<span>{name}<small>{facts}</small>{under}</span></li> }
        .into_any()
}

fn reasoning(here: Here, it: &Value) -> AnyView {
    let (roots, missing) = objects(it.get("roots"));
    let sure = it.get("confidence").and_then(Value::as_f64);
    let sure = sure.map(|it| format!("{:.0} %", it * 100.0));
    let nodes = number(it, &["node_count"]).unwrap_or(roots.len() as u64);
    let one = move |it: Value| thought(here, &it, 0);
    view! {
        <section class="po-ours-one">
            <p>{icon(lu::LuBrain)}<b><bdi>{said(it, "request").to_string()}</bdi></b>
                <small>{sure.map(|it| view! { <span>{tr!("front.chat.known.sure", share = it)}</span> })}<span>{trn!("chatA-tools.list.resultOne", "chatA-tools.list.resultMany", nodes as usize)}</span></small></p>
            {several(roots, missing, SOME, one)}
        </section>
    }
    .into_any()
}

// ============================================================================
// Anything else
// ============================================================================

/// A number as one reads it. Names and flags of the wire stay as they are.
fn plainly(it: &Value) -> Option<String> {
    match it {
        Value::Bool(it) => Some(if *it { "✓" } else { "✗" }.to_string()),
        Value::Number(it) if it.is_f64() => {
            let said = format!("{:.3}", it.as_f64()?);
            Some(said.trim_end_matches('0').trim_end_matches('.').to_string())
        }
        Value::Number(it) => Some(it.to_string()),
        Value::String(it) if !it.trim().is_empty() => Some(compact::shortened(it).trim().into()),
        _ => None,
    }
}

/// Everything that it says, under its names.
fn plain(here: Here, all: &Map<String, Value>, depth: usize) -> AnyView {
    /// Longer than this, a text is not a fact.
    const SHORT: usize = 90;
    let (mut facts, mut texts_of, mut parts) = (Vec::new(), Vec::new(), Vec::new());
    for (name, it) in all {
        let title = words::spelled(name);
        if let Some(says) = plainly(it) {
            match says.chars().count() > SHORT || says.contains('\n') {
                true => texts_of.push((title, says)),
                false => facts.push((name.clone(), title, says)),
            }
        } else if let Some(all) = it.as_object().filter(|it| !it.is_empty()) {
            if depth < DEEPEST {
                let inside = drawn(here, it).unwrap_or_else(|| plain(here, all, depth + 1));
                parts.push(view! { <details><summary>{icon(lu::LuChevronRight)}{title}</summary>{inside}</details> }.into_any());
            }
        } else if let (all, missing) = objects(Some(it))
            && !all.is_empty()
        {
            let count = all.len() + missing;
            let kind = ours::kind_in(name).unwrap_or("");
            let title = things::kinds_of(kind).unwrap_or(title);
            let root = ours::folder(&all, kind);
            let one = move |it: Value| {
                let row = ours::row_with(here, kind, &it, &root, ().into_any());
                let fields = it.as_object().cloned().unwrap_or_default();
                row.unwrap_or_else(|| view! { <li>{plain(here, &fields, DEEPEST)}</li> }.into_any())
            };
            parts.push(part(title, count, several(all, missing, SOME, one)));
        } else {
            let (all, missing) = texts(Some(it));
            let count = all.len() + missing;
            let one = |it: String| view! { <li><span><bdi>{it}</bdi></span></li> }.into_any();
            if count > 0 {
                parts.push(part(title, count, several(all, missing, SOME, one)));
            }
        }
    }
    let fact = |(name, title, says): (String, String, String)| {
        let says = match &*name {
            "status" => stands("", &says),
            _ => says.into_any(),
        };
        view! { <div><dt>{title}</dt><dd>{says}</dd></div> }
    };
    let text = |(title, says): (String, String)| {
        let says = Signal::stored(says);
        view! { <h4>{title}</h4><div class="po-ours-says"><Written text=says /></div> }
    };
    view! {
        {(!facts.is_empty()).then(|| view! { <dl class="po-ours-facts">{facts.into_iter().map(fact).collect_view()}</dl> })}
        {texts_of.into_iter().map(text).collect_view()}
        {parts}
    }
    .into_any()
}

/// Whatever says something, laid out by its names.
pub(super) fn any(here: Here, said: &Value) -> Option<AnyView> {
    let all = said.as_object().filter(|it| !it.is_empty())?;
    let inside = plain(here, all, 0);
    Some(view! { <section class="po-ours-one">{inside}</section> }.into_any())
}

// ============================================================================
// Which one it is
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    Calls,
    Impact,
    Imports,
    Symbols,
    Implementors,
    Traits,
    Blocks,
    References,
    Architecture,
    Dependencies,
    Critical,
    Waves,
    Reasoning,
}

/// By what it holds, and not by who asked: a tool has several names, an answer has one form.
fn shape(it: &Value) -> Option<Shape> {
    let all = it.as_object()?;
    let has = |name: &str| all.contains_key(name);
    let lists = |name: &str| all.get(name).is_some_and(Value::is_array);
    Some(match () {
        _ if lists("callers") || lists("callees") => Shape::Calls,
        _ if lists("directly_affected") || has("risk_level") && !has("id") => Shape::Impact,
        _ if lists("imported_by") && lists("imports") => Shape::Imports,
        _ if lists("functions") && has("path") => Shape::Symbols,
        _ if lists("implementors") => Shape::Implementors,
        _ if lists("impl_blocks") => Shape::Blocks,
        _ if lists("traits") && has("type_name") => Shape::Traits,
        _ if lists("references") => Shape::References,
        _ if lists("key_files") && lists("languages") => Shape::Architecture,
        _ if lists("nodes") && lists("edges") => Shape::Dependencies,
        _ if lists("tasks") && has("length") => Shape::Critical,
        _ if lists("waves") => Shape::Waves,
        _ if lists("roots") && has("request") => Shape::Reasoning,
        _ => return None,
    })
}

pub(super) fn drawn(here: Here, said: &Value) -> Option<AnyView> {
    let list = |name: &str| said.get(name).cloned().unwrap_or_default();
    Some(match shape(said)? {
        Shape::Calls => call_graph(here, said),
        Shape::Impact => impact(here, said),
        Shape::Imports => imports(here, said),
        Shape::Symbols => symbols(here, said),
        Shape::Implementors => {
            let title = tr!("chatA-tools.code.symbols.implementations");
            blocks(here, title, &list("implementors"))
        }
        Shape::Traits => blocks(
            here,
            tr!("chatA-tools.code.symbols.traits"),
            &list("traits"),
        ),
        Shape::Blocks => {
            let title = tr!("chatA-tools.code.symbols.impls");
            blocks(here, title, &list("impl_blocks"))
        }
        Shape::References => references(here, &list("references")),
        Shape::Architecture => architecture(here, said),
        Shape::Dependencies => dependencies(here, said),
        Shape::Critical => path(here, tr!("siteChat.progress.criticalPath"), &list("tasks")),
        Shape::Waves => waves(here, &list("waves")),
        Shape::Reasoning => reasoning(here, said),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_answer_is_known_by_what_it_holds() {
        for (it, is) in [
            (
                json!({"name": "f", "callers": [], "callees": ["g"]}),
                Some(Shape::Calls),
            ),
            (
                json!({"target": "a.rs", "directly_affected": []}),
                Some(Shape::Impact),
            ),
            (
                json!({"imports": [], "imported_by": []}),
                Some(Shape::Imports),
            ),
            (
                json!({"path": "a.rs", "functions": []}),
                Some(Shape::Symbols),
            ),
            (json!({"type_name": "A", "traits": []}), Some(Shape::Traits)),
            (json!({"nodes": [], "edges": []}), Some(Shape::Dependencies)),
            (json!({"tasks": [], "length": 0}), Some(Shape::Critical)),
            (json!({"request": "?", "roots": []}), Some(Shape::Reasoning)),
            (json!({"id": "1", "title": "t", "tasks": []}), None),
            (json!([1]), None),
        ] {
            assert_eq!(shape(&it), is, "{it}");
        }
    }

    #[test]
    fn the_nearest_calls_come_first_and_the_others_are_only_named() {
        let names = json!([
            "far",
            "near",
            "… [12 more items elided — artefact ab, 90 lines]"
        ]);
        let details = json!([{"name": "near", "file_path": "/a/b.rs"}]);
        let (all, missing) = calls(Some(&names), Some(&details));
        let near = Call {
            name: "near".into(),
            path: Some("/a/b.rs".into()),
        };
        let far = Call {
            name: "far".into(),
            path: None,
        };
        assert_eq!((all, missing), (vec![near, far], 12));
    }

    #[test]
    fn paths_are_said_from_the_folder_that_they_share() {
        let all = ["/p/src/a/x.rs", "/p/src/b.rs", "/p/src/a/y.rs"];
        let files = Files::of(all.into_iter());
        assert_eq!(files.folder, "/p/src");
        assert_eq!(files.short("/p/src/a/x.rs"), "a/x.rs");
        assert_eq!(files.short("/autre/z.rs"), "/autre/z.rs");
        assert_eq!(
            Files::of(["/p/src/a.rs"].into_iter()).short("/p/src/a.rs"),
            "a.rs"
        );
        // `/p/srcs` is not in `/p/src`.
        assert_eq!(folder_of(["/p/src/a.rs", "/p/srcs/b.rs"].into_iter()), "/p");
    }

    #[test]
    fn what_waits_comes_after_what_it_waits_for() {
        let task = |id: &str, status: &str| json!({"id": id, "title": id, "status": status});
        let nodes = [
            task("c", "pending"),
            task("b", "in_progress"),
            task("a", "completed"),
        ];
        let edge = |from: &str, to: &str| (from.to_string(), to.to_string());
        let edges = [
            edge("c", "b"),
            edge("b", "a"),
            edge("c", "a"),
            edge("c", "gone"),
        ];
        let all = in_order(&nodes, &edges);
        let said: Vec<_> = all
            .iter()
            .map(|it| (said(&it.it, "id"), it.for_many, it.behind, it.depth))
            .collect();
        assert_eq!(said, [("a", 0, 2, 0), ("b", 1, 1, 1), ("c", 2, 0, 2)]);
        let text = written(&nodes, &edges);
        assert!(
            text.contains("n2[\"✓ a\"]") && text.contains("n1 --> n0"),
            "{text}"
        );
        // One that waits for itself, through another, is drawn all the same.
        let round = [edge("a", "b"), edge("b", "a")];
        assert_eq!(in_order(&nodes, &round).len(), 3);
    }

    #[test]
    fn a_fact_is_said_plainly() {
        assert_eq!(plainly(&json!(0.36377)).as_deref(), Some("0.364"));
        assert_eq!(plainly(&json!(2.0)).as_deref(), Some("2"));
        assert_eq!(plainly(&json!(true)).as_deref(), Some("✓"));
        assert_eq!(plainly(&json!("")), None);
        assert_eq!(plainly(&json!(null)), None);
    }
}
