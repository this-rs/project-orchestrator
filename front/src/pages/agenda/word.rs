//! What the day comes to, in one sentence, and where to begin: whoever waits for an answer first, then what stopped, then
//! what one planned. Nothing is scored: what has waited the longest comes first.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::attention::{RunnerState, WavePointStatus, WaveSummaryDto};
use uuid::Uuid;

use crate::nav::{self, Concept};
use crate::pages::activity::bands::{Asked, Stopped};
use crate::pages::activity::now::{Now, goes_to};
use crate::pages::activity::runs::{in_words, tone_of};
use crate::pages::activity::waits::is_taken;
use crate::shell::Here;
use crate::ui::{RelativeTime, Ring, icon, percent, words};
use crate::{tr, trn};

/// What one planned, and what is left of it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Planned {
    pub left: Vec<(Uuid, String)>,
    pub done: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Word {
    /// So many wait for an answer. The oldest: what it is called, and since when.
    Asked(usize, String, i64),
    /// So many stopped, and can go on. The oldest, the same way.
    Stopped(usize, String, i64),
    /// What stopped cannot go on: this plan runs, and only one does at a time.
    Taken(Uuid, String),
    /// Not everything could be read: there may be more to do than what is there.
    Partly,
    /// So many are left of what one planned, and this one is the next.
    Left(usize, Uuid, String),
    /// All that one planned is done.
    Over,
    /// So many go on by themselves.
    Calm(usize),
    Free,
}

fn untitled(name: &Option<String>) -> String {
    name.clone().unwrap_or_else(|| tr!("front.now.untitled"))
}

pub fn word(
    asked: &[Asked],
    stopped: &[Stopped],
    runner: &RunnerState,
    is_whole: bool,
    planned: &Planned,
    works: usize,
) -> Word {
    if let Some(it) = asked.first() {
        let name = untitled(&it.from.conversation);
        let since = it.request.requested_at.timestamp_millis();
        return Word::Asked(asked.len(), name, since);
    }
    let can_go_on = |it: &Stopped| match it {
        Stopped::Plan(it) => {
            let plan = it.plan.as_ref().filter(|_| it.resume.is_some())?;
            let is_free = is_taken(runner, plan.id).is_none();
            is_free.then(|| (it.title.clone(), it.since.timestamp_millis()))
        }
        Stopped::Request(it, from) => Some((
            untitled(&from.conversation),
            it.requested_at.timestamp_millis(),
        )),
    };
    if let Some((name, since)) = stopped.iter().find_map(can_go_on) {
        return Word::Stopped(stopped.len(), name, since);
    }
    if let (false, Some(by)) = (stopped.is_empty(), &runner.busy_with) {
        return Word::Taken(by.plan_id, by.plan_title.clone());
    }
    if !is_whole {
        return Word::Partly;
    }
    match (planned.left.first(), planned.done, works) {
        (Some((id, name)), ..) => Word::Left(planned.left.len(), *id, name.clone()),
        (None, 1.., _) => Word::Over,
        (None, 0, 1..) => Word::Calm(works),
        (None, 0, 0) => Word::Free,
    }
}

/// The states of a task that moved, in the order in which they go round.
const ROUND: [WavePointStatus; 5] = [
    WavePointStatus::Done,
    WavePointStatus::Running,
    WavePointStatus::Waiting,
    WavePointStatus::Blocked,
    WavePointStatus::Failed,
];

/// How far the plans that one follows are, all together.
#[component]
fn HowFar(now: Now) -> impl IntoView {
    move || {
        let waves = now.waves.get();
        let plans = waves
            .values()
            .filter(|it| it.iter().any(|it| !it.points.is_empty()));
        let plans = plans.count();
        let all: Vec<WaveSummaryDto> = waves.into_values().flatten().collect();
        let points = all.iter().flat_map(|it| &it.points);
        let points: Vec<_> = points.map(|it| it.status).collect();
        let count = |status| points.iter().filter(|it| **it == status).count();
        let (done, whole) = (count(WavePointStatus::Done), points.len());
        let parts = ROUND.map(|it| (count(it), tone_of(it))).to_vec();
        (whole > 0).then(|| {
            view! {
                <div class="po-far">
                    <Ring parts=parts whole=whole>{percent(done as f64 / whole as f64)}</Ring>
                    <p>
                        <b>{tr!("front.day.far", done = done, total = whole)}</b>
                        <span>{trn!("front.day.plans.one", "front.day.plans.other", plans)}</span>
                        <small>{in_words(&all)}</small>
                    </p>
                </div>
            }
        })
    }
}

/// What waits in the other workspaces.
#[component]
fn Others(now: Now) -> impl IntoView {
    let lane = |it: crate::pages::activity::now::Elsewhere| {
        let href = nav::in_workspace(true, &it.slug, Concept::Today.segment());
        let asked = (it.asked > 0).then(|| {
            trn!(
                "front.now.sum.asked.one",
                "front.now.sum.asked.other",
                it.asked
            )
        });
        let stopped = (it.stopped > 0).then(|| {
            trn!(
                "front.now.sum.stopped.one",
                "front.now.sum.stopped.other",
                it.stopped
            )
        });
        let says = asked.into_iter().chain(stopped).collect::<Vec<_>>();
        view! { <li><a class="po-link" href=href><bdi>{it.name}</bdi></a>" "<small>{says.join(" · ")}</small></li> }
    };
    move || {
        let others = now.elsewhere.get();
        (!others.is_empty()).then(|| view! {
            <div class="po-elsewhere"><p>{tr!("front.day.elsewhere")}</p><ul>{others.into_iter().map(lane).collect_view()}</ul></div>
        })
    }
}

/// The day, in one sentence. `planned` is none until it is read.
#[component]
pub fn InAWord(now: Now, #[prop(into)] planned: Signal<Option<Planned>>) -> impl IntoView {
    let here = Here::using();
    let word = Memo::new(move |_| {
        let planned = planned.get().filter(|_| now.is_known())?;
        let (asked, stopped) = (now.asked.read(), now.stopped.read());
        let is_whole = now.missing().is_empty();
        let works = now.works.get();
        Some(word(
            &asked,
            &stopped,
            &now.runner.read(),
            is_whole,
            &planned,
            works,
        ))
    });
    // The first one: what it is called, and where it is.
    let first = |name: String, to: &'static str, since: i64| {
        let name = words::title(&name).unwrap_or(name);
        view! {
            {tr!("front.day.first")}" "
            <button type="button" class="po-link" on:click=move |_| goes_to(to)><bdi>{name}</bdi></button>" "
            <RelativeTime ms=since />
        }
        .into_any()
    };
    let leads = move |concept: Concept, id: Uuid, name: String| {
        let href = here.one(concept, id);
        view! { <a class="po-link" href=href><bdi>{name}</bdi></a> }
    };
    let says = move || {
        let calm = || tr!("front.day.calmWhy").into_any();
        let (says, why) = match word.get()? {
            Word::Asked(n, name, since) => (
                trn!("front.day.asked.one", "front.day.asked.other", n),
                first(name, "asked", since),
            ),
            Word::Stopped(n, name, since) => (
                trn!("front.day.stopped.one", "front.day.stopped.other", n),
                first(name, "stopped", since),
            ),
            Word::Taken(id, name) => {
                let by = leads(Concept::Plans, id, name);
                let why = view! { {tr!("front.now.taken")}" "{by} };
                (tr!("front.day.stuck"), why.into_any())
            }
            Word::Partly => (
                tr!("front.day.partly"),
                tr!("front.now.incomplete", what = now.missing().join(", ")).into_any(),
            ),
            Word::Left(n, id, name) => {
                let it = leads(Concept::Tasks, id, name);
                let why = view! { {tr!("front.day.first")}" "{it} };
                let says = trn!("front.day.left.one", "front.day.left.other", n);
                (says, why.into_any())
            }
            Word::Over => (tr!("front.day.over"), calm()),
            Word::Calm(n) => (
                trn!("front.day.calm.one", "front.day.calm.other", n),
                calm(),
            ),
            Word::Free => (tr!("front.day.free"), calm()),
        };
        Some(view! { <p class="po-word-says">{says}</p><p class="po-word-why">{why}</p> })
    };
    view! {
        <section class="po-word" aria-label=tr!("front.day.word")>
            <div>
                <div aria-live="polite">{says}</div>
                <Show when=move || word.read().is_none()><span class="po-skeleton po-word-comes"></span></Show>
                <Others now=now />
            </div>
            <HowFar now=now />
        </section>
    }
}

/// Asks something about the day: a conversation begins with it, beside the page.
#[component]
pub fn Ask() -> impl IntoView {
    let chat = crate::chat::Chat::using();
    let text = RwSignal::new(String::new());
    let field = NodeRef::<leptos::html::Input>::new();
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        let said = text.get_untracked().trim().to_string();
        if !said.is_empty() {
            text.set(String::new());
            chat.asks(said);
        }
    };
    // It is put where one writes: one reads it, and says it in one's own way, before it leaves.
    let some = [
        tr!("front.day.ask.organize"),
        tr!("front.day.ask.moved"),
        tr!("front.day.ask.tomorrow"),
    ];
    let some = some.map(|says| {
        let puts = says.clone();
        let put = move |_| {
            text.set(puts.clone());
            if let Some(field) = field.get_untracked() {
                let _ = field.focus();
            }
        };
        view! { <button type="button" class="po-now-sum" on:click=put>{says}</button> }
    });
    view! {
        <form class="po-day-ask" on:submit=submit>
            <div>
                <input node_ref=field type="text" class="vw-champ-saisie" dir="auto" enterkeyhint="send" autocomplete="off"
                    placeholder=tr!("front.day.ask.hint") aria-label=tr!("front.day.ask.label")
                    prop:value=text on:input=move |event| text.set(event_target_value(&event)) />
                <button type="submit" class="vw-bouton vw-bouton--primaire" disabled=move || text.read().trim().is_empty()>
                    {icon(lu::LuSendHorizontal)}{tr!("front.day.ask.send")}
                </button>
            </div>
            <p>{some.into_iter().collect_view()}</p>
        </form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use po_contract::attention::{RunnerOccupant, RunnerStatus, Thread};
    use serde_json::json;

    const AT: &str = "2026-12-29T10:00:00Z";

    fn plan(n: u128) -> Stopped {
        let id = Uuid::from_u128(n);
        let it: Thread = serde_json::from_value(json!({
            "id": id, "title": format!("Plan {n}"), "workspace": "here", "band": "stuck", "stuck_reason": "failed",
            "plan": {"id": id, "title": format!("Plan {n}")}, "run": null, "session_ids": [], "sessions": [],
            "since": AT, "age_secs": 60, "waves": [], "blocked_tasks": [],
            "resume": {"done_count": 1, "skipped_blocked": [], "rerun_count": 1}
        }))
        .unwrap();
        Stopped::Plan(Box::new(it))
    }

    fn runs(plan: Option<u128>) -> RunnerState {
        let since = AT.parse().unwrap();
        let busy_with = plan.map(|n| RunnerOccupant {
            plan_id: Uuid::from_u128(n),
            plan_title: format!("Plan {n}"),
            run_id: Uuid::nil(),
            workspace: "here".into(),
            since,
        });
        let status = match busy_with {
            Some(_) => RunnerStatus::Busy,
            None => RunnerStatus::Free,
        };
        RunnerState { status, busy_with }
    }

    #[test]
    fn the_day_begins_with_what_one_can_do_now() {
        let left = |all: &[&str], done| Planned {
            left: all.iter().map(|it| (Uuid::nil(), it.to_string())).collect(),
            done,
        };
        let of = |stopped: &[Stopped], runner, is_whole, planned: Planned, works| {
            word(&[], stopped, &runs(runner), is_whole, &planned, works)
        };
        let stopped = [plan(1), plan(2)];
        let since = 1_798_538_400_000;
        let first = Word::Stopped(2, "Plan 1".into(), since);
        assert_eq!(of(&stopped, None, true, left(&["One"], 0), 0), first);
        // Only the plan that runs can go on: the other one is not proposed.
        let second = Word::Stopped(2, "Plan 2".into(), since);
        assert_eq!(of(&stopped, Some(2), true, left(&[], 0), 1), second);
        let taken = Word::Taken(Uuid::from_u128(3), "Plan 3".into());
        assert_eq!(of(&stopped, Some(3), true, left(&["One"], 0), 1), taken);
        // What is not known is not said to be nothing.
        assert_eq!(of(&[], None, false, left(&[], 0), 2), Word::Partly);
        let next = Word::Left(2, Uuid::nil(), "One".into());
        assert_eq!(of(&[], None, true, left(&["One", "Two"], 1), 2), next);
        assert_eq!(of(&[], None, true, left(&[], 2), 2), Word::Over);
        assert_eq!(of(&[], None, true, left(&[], 0), 2), Word::Calm(2));
        assert_eq!(of(&[], None, true, left(&[], 0), 0), Word::Free);
    }
}
