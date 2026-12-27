//! What it gave itself to do, and those that it gave to others.

use leptos::prelude::*;
use serde_json::Value;

use super::{alone, said};
use crate::talk::transcript::Went;
use crate::tr;
use crate::ui::{Written, icon};
use icondata_lu as lu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    ToDo,
    Now,
    Done,
}

/// `todos` of the one, `plan` of the other.
pub fn all(input: &Value) -> Vec<(State, String)> {
    let all = input.get("todos").or_else(|| input.get("plan"));
    let all = all.and_then(Value::as_array).into_iter().flatten();
    let one = |it: &Value| {
        let state = match said(it, "status") {
            "completed" | "done" => State::Done,
            "in_progress" => State::Now,
            _ => State::ToDo,
        };
        let names = match state {
            State::Now => ["activeForm", "content", "step"],
            _ => ["content", "step", "activeForm"],
        };
        let text = names.into_iter().map(|name| said(it, name));
        let text = text.into_iter().find(|it| !it.is_empty())?;
        Some((state, text.to_string()))
    };
    all.filter_map(one).collect()
}

pub fn gist(input: &Value) -> String {
    let all = all(input);
    let done = all.iter().filter(|it| it.0 == State::Done).count();
    let now = all.iter().find(|it| it.0 == State::Now);
    let now = now.map(|it| format!(" — {}", it.1)).unwrap_or_default();
    format!("{done}/{}{now}", all.len())
}

pub fn drawn(input: &Value) -> AnyView {
    let all = all(input);
    let (done, many) = (
        all.iter().filter(|it| it.0 == State::Done).count(),
        all.len(),
    );
    let share = done as f64 / many.max(1) as f64 * 100.0;
    let one = |(state, text): (State, String)| {
        let (class, drawing) = match state {
            State::Done => ("po-todo po-todo--done", lu::LuCheck),
            State::Now => ("po-todo po-todo--now", lu::LuArrowRight),
            State::ToDo => ("po-todo", lu::LuCircle),
        };
        view! { <li class=class>{icon(drawing)}<span dir="auto">{text}</span></li> }
    };
    view! {
        <div class="po-todos">
            <p class="po-todos-far"><span style=format!("--po-share: {share:.0}%")></span><b>{done}"/"{many}</b></p>
            <ul>{all.into_iter().map(one).collect_view()}</ul>
        </div>
    }
    .into_any()
}

/// What it was asked: a text, that somebody wrote for somebody.
pub fn asked(input: &Value) -> AnyView {
    let asked = said(input, "prompt").to_string();
    view! {
        <details class="po-agent-asked">
            <summary>{icon(lu::LuChevronRight)}{tr!("chatA-tools.agent.asked")}</summary>
            <div class="po-agent-says"><Written text=Signal::stored(asked) /></div>
        </details>
    }
    .into_any()
}

/// What it answered, once it did all that it did.
pub fn answer(result: Option<&str>, went: Went) -> AnyView {
    let Some(it) = result.map(alone).filter(|it| !it.is_empty()) else {
        let runs = (went == Went::Runs).then(|| {
            view! {
                <p class="po-tool-wait"><i class="po-dot po-dot--works"></i>{tr!("chatA-tools.agent.running")}</p>
            }
        });
        return runs.into_any();
    };
    let name = match went {
        Went::Wrong => tr!("chatA-tools.agent.failed"),
        _ => tr!("chatA-tools.agent.answer"),
    };
    let text = Signal::stored(it.to_string());
    view! { <p class="po-code-name">{name}</p><div class="po-agent-says"><Written text=text /></div> }
        .into_any()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_is_to_do_is_said_whoever_writes_it() {
        let todos = json!({"todos": [
            {"content": "Lire", "status": "completed", "activeForm": "Lit"},
            {"content": "Porter", "status": "in_progress", "activeForm": "Porte"},
            {"content": "", "status": "pending"},
            {"content": "Dire", "status": "pending"},
        ]});
        assert_eq!(gist(&todos), "1/3 — Porte");
        let plan = json!({"plan": [{"step": "Lire", "status": "done"}, {"step": "Dire", "status": "pending"}]});
        assert_eq!(
            all(&plan),
            [(State::Done, "Lire".into()), (State::ToDo, "Dire".into())]
        );
        assert_eq!(gist(&plan), "1/2");
    }
}
