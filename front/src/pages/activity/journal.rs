//! What happens, line by line, the last one first. It is taken up again where one left it after a cut, and what happened
//! before one came is there too, as far as the server remembers it.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};

use leptos::prelude::*;
use po_contract::activity::{ActivityCategory, ActivityEvent, ActivityFrame};

use super::runs::run_stands;
use crate::live::Line;
use crate::moment::{Moment, instant};
use crate::nav::Concept;
use crate::shell::Here;
use crate::ui::{Choice, Search, Select, stands, things, words};
use crate::wire::{self, Hears};
use crate::{tr, trn};

/// How many lines are kept: the server has the rest.
const KEPT: usize = 300;

/// What happened to one thing, and how many times the same in a row.
#[derive(Debug, Clone, PartialEq)]
struct Told {
    it: ActivityEvent,
    times: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct Lines {
    /// The last one first.
    all: VecDeque<Told>,
    /// How many were never told; 0 when nobody knows. None: nothing is missing.
    hole: Option<u64>,
    /// What they said that things are called.
    names: Names,
}

impl Lines {
    fn takes(&mut self, it: ActivityEvent) {
        learns(&mut self.names, &it);
        let is_same = |told: &Told| {
            let of =
                |it: &ActivityEvent| (it.entity_id.clone(), it.action.clone(), it.status.clone());
            of(&told.it) == of(&it)
        };
        match self.all.front_mut().filter(|told| is_same(told)) {
            Some(told) => {
                *told = Told {
                    it,
                    times: told.times + 1,
                }
            }
            None => {
                self.all.push_front(Told { it, times: 1 });
                self.all.truncate(KEPT);
            }
        }
    }
}

struct Ear {
    workspace: String,
    /// The last one that was heard.
    last: Cell<u64>,
    lines: RwSignal<Lines>,
}

impl Hears for Ear {
    fn at(&self) -> (String, Vec<(&'static str, String)>) {
        let query = vec![
            ("workspace_slug", self.workspace.clone()),
            ("last_seq", self.last.get().to_string()),
        ];
        ("/ws/activity".to_string(), query)
    }

    fn hears(&self, said: &str) -> bool {
        // What this version cannot read hides nothing of the rest.
        match serde_json::from_str(said) {
            Ok(ActivityFrame::Activity { event }) => {
                self.last.set(event.seq);
                self.lines.try_update(|lines| lines.takes(event));
            }
            // Whoever comes is told what the server still knows: nothing of it was lost here.
            Ok(ActivityFrame::LagDropped { skipped }) if self.last.get() > 0 => {
                self.last.set(0);
                self.lines.try_update(|lines| lines.hole = Some(skipped));
            }
            _ => {}
        }
        true
    }
}

/// The family of the filter, and what it is.
fn kind_of(it: &ActivityEvent) -> (&'static str, String) {
    match it.category {
        ActivityCategory::PlanRun => ("plan_run", tr!("nomenclature.plans.singular")),
        ActivityCategory::ProtocolRun => ("protocol_run", tr!("nomenclature.protocols.singular")),
        ActivityCategory::ChatSession => ("chat_session", tr!("graph.types.chat_session")),
        ActivityCategory::Entity | ActivityCategory::System => {
            ("entity", things::kind_of(&it.entity_type))
        }
    }
}

/// What was done, in a word.
fn did(action: &str) -> String {
    match action {
        "created" => tr!("front.now.did.created"),
        "updated" => tr!("front.now.did.updated"),
        "deleted" => tr!("front.now.did.deleted"),
        "linked" => tr!("front.now.did.linked"),
        "unlinked" => tr!("front.now.did.unlinked"),
        "progress" => tr!("activity.lifecycle.progress"),
        "synced" => tr!("front.now.did.synced"),
        other => words::spelled(other),
    }
}

/// What the things of the journal are called, by what they are known by: an event does not always say it.
pub type Names = HashMap<String, String>;

fn called(it: &ActivityEvent, names: &Names) -> Option<String> {
    let said = it.title.as_deref().and_then(words::title);
    let known = |id: &str| words::title(names.get(id)?);
    let plan = || known(plan_of(it)?);
    said.or_else(|| known(&it.entity_id)).or_else(plan)
}

/// The run of a plan has neither a name nor a page of its own: its plan has.
fn plan_of(it: &ActivityEvent) -> Option<&str> {
    let is_a_run = it.category == ActivityCategory::PlanRun;
    let plan = is_a_run.then(|| it.detail.get("plan_id")?.as_str());
    plan.flatten()
}

/// What an event says a thing is called, for those that tell of it without its name.
fn learns(names: &mut Names, it: &ActivityEvent) {
    if let Some(title) = &it.title {
        names.insert(it.entity_id.clone(), title.clone());
    }
    let title = it.detail.get("plan_title").and_then(|it| it.as_str());
    if let Some((plan, title)) = plan_of(it).zip(title) {
        names.insert(it.entity_id.clone(), title.to_string());
        names.insert(plan.to_string(), title.to_string());
    }
}

/// Whether a line says all these words.
fn says(it: &ActivityEvent, names: &Names, words: &str) -> bool {
    let all = [
        &called(it, names).unwrap_or_default(),
        &kind_of(it).1,
        &it.entity_id,
        &it.entity_type,
        &it.action,
        it.status.as_ref().unwrap_or(&it.action),
    ];
    let all = all.map(|it| it.to_lowercase()).join(" ");
    let mut words = words.split_whitespace();
    words.all(|word| all.contains(&word.to_lowercase()))
}

#[component]
fn OneLine(told: Told, names: Memo<Names>) -> impl IntoView {
    let here = Here::using();
    let Told { it, times } = told;
    let (class, kind) = kind_of(&it);
    let of = it.clone();
    let name = Memo::new(move |_| called(&of, &names.read()));
    let at = instant(&it.ts).map(Moment::at);
    let at = at.map(|at| format!("{:02}:{:02}", at.hour, at.minute));
    let itself = (&*it.entity_type, &*it.entity_id);
    let (what, id) = plan_of(&it).map_or(itself, |plan| ("plan", plan));
    let href = here.leads_to(what, id);
    let is_led = href.with_untracked(Option::is_some);
    let led = move |name: String| match is_led {
        true => {
            view! { <a class="po-link" href=move || href.get()><bdi>{name}</bdi></a> }.into_any()
        }
        false => view! { <bdi>{name}</bdi> }.into_any(),
    };
    // One that nobody names is told by what it is, once.
    let what = move || {
        match name.get() {
        Some(name) => view! {
            <span class="po-told-kind"><i aria-hidden="true"></i>{kind.clone()}</span>
            <span class="po-told-name">{led(name)}</span>
        }
        .into_any(),
        None => view! {
            <span class="po-told-kind po-told-kind--alone"><i aria-hidden="true"></i>{led(kind.clone())}</span>
        }
        .into_any(),
    }
    };
    let went = match &it.status {
        Some(status) if class == "plan_run" => run_stands(status),
        Some(status) => stands(&it.entity_type, status),
        None => view! { <span>{did(&it.action)}</span> }.into_any(),
    };
    view! {
        <li class=format!("po-told po-told--{class}")>
            <time datetime=it.ts.clone()>{at}</time>
            {what}
            <span class="po-told-went">{went}{(times > 1).then(|| view! { <small>"×"{times}</small> })}</span>
        </li>
    }
}

/// Whether the journal is open: what is on the page is true as long as it is.
#[component]
pub fn IsLive(#[prop(into)] line: Signal<Line>) -> impl IntoView {
    let says = move || match line.get() {
        Line::Open => ("po-live--open", tr!("activity.hub.connectionLive")),
        Line::Opening => (
            "po-live--opening",
            tr!("activity.hub.connectionReconnecting"),
        ),
        Line::Cut => ("po-live--cut", tr!("activity.hub.connectionReconnecting")),
    };
    view! { <span class=move || format!("po-live {}", says().0) role="status"><i aria-hidden="true"></i>{move || says().1}</span> }
}

/// Of one workspace: another one has another journal.
#[component]
pub fn Journal(
    workspace: String,
    line: RwSignal<Line>,
    #[prop(into)] names: Signal<Names>,
) -> impl IntoView {
    let lines = RwSignal::new(Lines::default());
    let open = wire::open(Ear {
        workspace,
        last: Cell::new(0),
        lines,
    });
    Effect::new(move |_| line.set(open.get()));
    // The last word is the one that counts.
    let said = Memo::new(move |_| lines.read().names.clone());
    let names = Memo::new(move |_| {
        let mut names = names.get();
        names.extend(said.get());
        names
    });
    let (words, kind) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    let kinds = [
        ("", tr!("activity.hub.all")),
        ("plan_run", Concept::Plans.name()),
        ("protocol_run", Concept::Protocols.name()),
        ("chat_session", tr!("activity.hub.conversations")),
        ("entity", tr!("activity.hub.other")),
    ];
    let kinds = kinds.map(|(value, says)| Choice::new(value, says)).to_vec();
    let kept = Memo::new(move |_| {
        let (lines, words, kind, names) = (lines.read(), words.read(), kind.read(), names.read());
        let is_it = |told: &&Told| {
            (kind.is_empty() || kind_of(&told.it).0 == *kind) && says(&told.it, &names, &words)
        };
        lines.all.iter().filter(is_it).cloned().collect::<Vec<_>>()
    });
    let hole = move || {
        let hole = lines.read().hole?;
        let says = match hole {
            0 => tr!("front.now.lost"),
            n => trn!("front.now.missed.one", "front.now.missed.other", n as usize),
        };
        Some(view! { <p class="po-hint" role="status">{says}</p> })
    };
    view! {
        <div class="po-filters-line po-journal-asks">
            <Search words=words hint=tr!("ui.searchPlaceholder") />
            <Select label=tr!("activity.hub.filterType") choices=kinds value=kind />
        </div>
        {hole}
        <Show when=move || !kept.read().is_empty() fallback=|| view! { <p class="po-hint">{tr!("activity.hub.logEmpty")}</p> }>
            <ol class="po-journal" reversed aria-label=tr!("activity.hub.log") tabindex="0">
                <For each=move || kept.get() key=|it| (it.it.seq, it.times) let(told)><OneLine told=told names=names /></For>
            </ol>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn event(seq: u64, id: &str, status: &str) -> ActivityEvent {
        ActivityEvent {
            seq,
            ts: "2026-12-28T10:00:00Z".into(),
            category: ActivityCategory::Entity,
            entity_type: "task".into(),
            entity_id: id.into(),
            action: "status_changed".into(),
            project_id: None,
            title: Some("Write the journal".into()),
            status: Some(status.into()),
            detail: Value::Null,
        }
    }

    #[test]
    fn the_last_line_is_first_and_what_repeats_is_one() {
        let mut lines = Lines::default();
        for (seq, id, status) in [
            (1, "a", "pending"),
            (2, "b", "pending"),
            (3, "b", "pending"),
            (4, "b", "completed"),
        ] {
            lines.takes(event(seq, id, status));
        }
        let all: Vec<_> = lines.all.iter().map(|it| (it.it.seq, it.times)).collect();
        assert_eq!(all, [(4, 1), (3, 2), (1, 1)]);
        (5..2_000).for_each(|n| lines.takes(event(n, &n.to_string(), "pending")));
        assert_eq!(lines.all.len(), KEPT);
    }

    #[test]
    fn one_looks_for_a_line_with_words() {
        let it = event(1, "abc", "completed");
        let says = |words| says(&it, &Names::new(), words);
        assert!(says("") && says("journal task") && says("COMPLETED abc"));
        assert!(!says("journal plan"));
    }

    #[test]
    fn what_an_event_does_not_name_is_named_by_what_is_known_of_it() {
        let mut it = event(1, "abc", "completed");
        let names = Names::from([("abc".to_string(), "Move the base".to_string())]);
        assert_eq!(called(&it, &names).as_deref(), Some("Write the journal"));
        it.title = None;
        assert_eq!(called(&it, &names).as_deref(), Some("Move the base"));
        assert!(says(&it, &names, "base"));
        assert_eq!(called(&it, &Names::new()), None);
    }

    #[test]
    fn a_plan_that_runs_is_named_by_the_line_that_began_it() {
        let run = |seq, detail| ActivityEvent {
            category: ActivityCategory::PlanRun,
            title: None,
            detail,
            ..event(seq, "run", "running")
        };
        let mut lines = Lines::default();
        lines.takes(run(
            1,
            json!({"plan_id": "p", "plan_title": "Move the base"}),
        ));
        lines.takes(run(2, json!({"plan_id": "p", "wave": 1})));
        let plan = ActivityEvent {
            title: None,
            ..event(3, "p", "completed")
        };
        for it in [run(4, json!({})), run(5, json!({"plan_id": "p"})), plan] {
            assert_eq!(called(&it, &lines.names).as_deref(), Some("Move the base"));
        }
    }
}
