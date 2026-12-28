//! What the agent of a run did: what it changed, with which tools, how long and for how much. It is read when one asks.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::Execution;
use uuid::Uuid;

use super::engine;
use super::piece::lasts;
use super::row::short_model;
use crate::api;
use crate::nav::Concept;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Tone, icon, things};

fn stands(status: &str) -> (Tone, String) {
    match status {
        "running" => (Tone::Progress, tr!("front.chat.ran.running")),
        "completed" => (Tone::Success, tr!("front.chat.ran.completed")),
        "failed" => (Tone::Danger, tr!("front.chat.ran.failed")),
        "timeout" => (Tone::Danger, tr!("front.chat.ran.timeout")),
        "interrupted" => (Tone::Warning, tr!("front.chat.ran.interrupted")),
        other => (Tone::Muted, other.to_string()),
    }
}

/// They are written as a list in a text; what is not one says nothing.
fn tools(said: &str) -> Vec<String> {
    let all: Vec<serde_json::Value> = serde_json::from_str(said).unwrap_or_default();
    let name = |it: serde_json::Value| match it {
        serde_json::Value::String(it) => Some(it),
        it => it.get("name")?.as_str().map(str::to_string),
    };
    all.into_iter().filter_map(name).collect()
}

/// Those of this conversation; of the whole run when none says which conversation it was.
fn its_own(all: Vec<Execution>, session: Uuid) -> Vec<Execution> {
    let is_its_own = |it: &Execution| it.session_id == Some(session);
    match all.iter().any(is_its_own) {
        true => all.into_iter().filter(is_its_own).collect(),
        false => all,
    }
}

#[component]
pub fn Ran(run: String, session: Uuid) -> impl IntoView {
    let path = format!("/api/runs/{}/agent-executions", api::encoded(&run));
    let all = reading(move || {
        let path = path.clone();
        async move { api::get::<Vec<Execution>>(&path).await }
    });
    move || {
        match all.get() {
        Answer::Waiting => view! { <p class="po-low">{tr!("chatA-activity.runs.loading")}</p> }.into_any(),
        Answer::Failed(why) if why.is_not_there() => nothing().into_any(),
        Answer::Failed(why) => view! { <p class="po-low" role="alert">{why.said()}</p> }.into_any(),
        Answer::Ready(all) => match its_own(all, session) {
            all if all.is_empty() => nothing().into_any(),
            all => view! { <ul class="po-ran">{all.into_iter().map(|it| view! { <One it=it /> }).collect_view()}</ul> }.into_any(),
        },
    }
    }
}

fn nothing() -> impl IntoView {
    view! { <p class="po-low">{tr!("chatA-activity.runs.noDetails")}</p> }
}

#[component]
fn One(it: Execution) -> impl IntoView {
    let here = Here::using();
    let (tone, says) = stands(&it.status);
    let ms = it
        .completed_at
        .map(|to| (to - it.started_at).num_milliseconds());
    let time = ms.filter(|it| *it >= 0).map(lasts);
    let costs = (it.cost_usd > 0.0).then(|| format!("${:.2}", it.cost_usd));
    let engine = it.provider_id.filter(|it| !it.is_empty());
    let model = it.model.map(|it| short_model(&it).to_string());
    let to = here.one(Concept::Tasks, it.task_id);
    let list = |name: String, drawing, all: Vec<String>| {
        (!all.is_empty()).then(|| {
            let one = move |it: String| view! { <li>{icon(drawing)}<bdi title=it.clone()>{it.clone()}</bdi></li> };
            view! { <section><h4>{name}</h4><ul>{all.into_iter().map(one).collect_view()}</ul></section> }
        })
    };
    let commits = it
        .commits
        .iter()
        .map(|it| it.chars().take(7).collect())
        .collect();
    let used = tools(&it.tools_used);
    let used = (!used.is_empty()).then(|| {
        let one = |it: String| view! { <span class="po-tag-s">{it}</span> };
        view! { <section><h4>{tr!("front.chat.ran.tools")}</h4><p>{used.into_iter().map(one).collect_view()}</p></section> }
    });
    let persona = it.persona_profile.trim().to_string();
    view! {
        <li>
            <p class="po-ran-head">
                <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span>
                {time.map(|it| view! { <span>{it}</span> })}{costs.map(|it| view! { <span>{it}</span> })}
                {engine.map(|it| view! { <span>{move || engine::name_of(&it)}</span> })}{model.map(|it| view! { <span>{it}</span> })}
                <a class="po-link" href=move || to.get()>{icon(things::drawing_of("task"))}{things::kind_of("task")}</a>
            </p>
            {list(tr!("front.chat.ran.files"), lu::LuFileCode, it.files_modified)}
            {list(tr!("commits.title"), lu::LuGitCommitHorizontal, commits)}
            {used}
            {(!persona.is_empty()).then(|| view! { <p class="po-low">{tr!("glossary.persona.label")}" : "<bdi>{persona}</bdi></p> })}
        </li>
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn what_was_used_is_read_as_it_is_written() {
        assert_eq!(tools(r#"["Bash", {"name": "Edit"}, 3]"#), ["Bash", "Edit"]);
        assert!(tools("").is_empty() && tools("{}").is_empty());
    }

    #[test]
    fn an_execution_is_that_of_its_conversation() {
        let one = |id: u128, session: Option<u128>| -> Execution {
            let said = json!({"id": Uuid::from_u128(id), "task_id": Uuid::from_u128(9), "session_id": session.map(Uuid::from_u128),
                "started_at": "2026-12-27T10:00:00Z", "status": "completed"});
            serde_json::from_value(said).unwrap()
        };
        let its = |all: Vec<Execution>| its_own(all, Uuid::from_u128(5)).len();
        assert_eq!(its(vec![one(1, Some(5)), one(2, Some(6))]), 1);
        assert_eq!(its(vec![one(1, None), one(2, None)]), 2);
    }
}
