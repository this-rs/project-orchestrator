//! The runs of the protocols: where each is, how long it takes, and what made it start.

use std::collections::BTreeMap;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::events::EntityType;
use po_contract::protocols::{RunSeen, RunStatus};
use serde_json::json;
use uuid::Uuid;

use super::{after, every};
use crate::api;
use crate::chat::{lasts, ticks};
use crate::moment::{Moment, in_full, now_ms};
use crate::nav::Concept;
use crate::pages::notes::with_all;
use crate::pages::plans::ALL;
use crate::pages::proposals::OfProject;
use crate::reading::{Known, Paged};
use crate::shell::{Here, listed};
use crate::ui::{
    Action, Choice, Empty, Fact, FilterBar, Listing, Notices, RelativeTime, Row, RowMenu, Select,
    Status, icon, shown, use_notices,
};
use crate::{tr, trn};

/// How many are read at once.
pub const AT_ONCE: usize = 25;

impl Known for RunSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

/// Enough of an id to know it from another.
pub fn mark(id: Uuid) -> String {
    id.simple().to_string()[..8].to_string()
}

/// How long it takes: while it goes on, the time goes by.
#[component]
pub fn Lasts(run: RunSeen) -> impl IntoView {
    let (from, to) = times(&run);
    let now = RwSignal::new(to);
    ticks(now, Signal::stored(run.completed_at.is_none()));
    view! { <span class="po-fact">{icon(lu::LuClock)}<bdi>{move || lasts(now.get() - from)}</bdi></span> }
}

/// How long it took, or has taken so far.
fn took(run: &RunSeen) -> String {
    let (from, to) = times(run);
    lasts(to - from)
}

/// When it started and when it ended, or now, in milliseconds since 1970.
fn times(run: &RunSeen) -> (i64, i64) {
    let ended = run.completed_at.map(|at| at.timestamp_millis());
    let to = ended.unwrap_or_else(now_ms);
    (run.started_at.timestamp_millis(), to)
}

/// What made it start, in words.
pub fn by(triggered_by: &str) -> String {
    let who = |who: &str| tr!("siteKnowledge.shared.by", who = who);
    match triggered_by.split_once(':') {
        None if triggered_by == "manual" => tr!("front.protocols.by.hand"),
        None => who(triggered_by),
        Some(("event", event)) => after(event),
        Some(("schedule", how_often)) => every(how_often),
        Some(("hierarchy", _)) => tr!("front.protocols.by.run"),
        Some((_, name)) => who(name),
    }
}

/// A run that goes on can be stopped where it is.
pub fn stops(notices: Notices, id: Uuid, then: impl Fn() + Copy + Send + Sync + 'static) -> Action {
    let stop = move || {
        leptos::task::spawn_local(async move {
            let at = format!("/api/protocols/runs/{id}/cancel");
            match api::change(Method::POST, &at, Some(&json!({}))).await {
                Ok(()) => notices.done(tr!("siteKnowledge.protocol.runCancelled")),
                Err(why) => notices.failed(why.said()),
            }
            then();
        });
    };
    Action::new(tr!("siteKnowledge.protocol.cancelRun"), lu::LuBan, stop).once_sure(
        tr!("siteKnowledge.protocol.cancelTitle"),
        tr!("siteKnowledge.protocol.cancelDescription"),
    )
}

/// One run. Among those of every protocol, it is called by its protocol; among those of one, by its state.
#[component]
pub fn RunRow(
    run: RunSeen,
    #[prop(into)] href: Signal<String>,
    /// It is the one that is looked at.
    #[prop(optional, into)]
    chosen: Signal<bool>,
    #[prop(optional)] of_one: bool,
    again: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let id = run.id;
    let state = run.state_name().map(str::to_string);
    let title = match of_one {
        true => state.clone(),
        false => run.protocol_name.clone(),
    };
    let title = title.unwrap_or_else(|| tr!("siteKnowledge.tree.runFallback"));
    let is_in = state
        .filter(|_| !of_one)
        .map(|state| tr!("siteKnowledge.tree.inState", state = state));
    let (goes_on, went) = (run.status == RunStatus::Running, run.states_visited.len());
    let (timed, by) = (run.clone(), by(&run.triggered_by));
    let status = run.status;
    let facts = move || {
        view! {
            {shown(&status)}
            {is_in.map(|says| view! { <Fact drawing=lu::LuFlag says=says /> })}
            <Lasts run=timed />
            {(went > 0).then(|| view! {
                <Fact drawing=lu::LuRoute says=trn!("siteKnowledge.shared.stateVisited.one", "siteKnowledge.shared.stateVisited.other", went) />
            })}
            <Fact says=by />
            <code class="po-low">{mark(id)}</code>
        }
    };
    let actions = goes_on.then(|| vec![stops(notices, id, move || again.run(()))]);
    let name = title.clone();
    view! {
        <Row title=title href=MaybeProp::derive(move || Some(href.get())) says=run.error.unwrap_or_default()
            tone=Signal::stored(status.tone()) chosen=chosen
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=run.started_at.timestamp_millis() /> })
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(move || actions.map(|actions| view! { <RowMenu of=name actions=actions /> })) />
    }
}

/// Those of every protocol of the workspace, the last one first.
#[component]
pub fn Runs(project: RwSignal<String>, status: RwSignal<String>) -> impl IntoView {
    let here = Here::using();
    let runs: Paged<RunSeen> = listed(
        "/api/protocols/runs",
        AT_ONCE,
        EntityType::ProtocolRun,
        move || vec![("project_id", project.get()), ("status", status.get())],
    );
    let statuses = RunStatus::all().into_iter();
    let statuses = statuses.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = StoredValue::new(with_all(tr!("siteKnowledge.shared.allStatuses"), statuses));
    let on = Signal::derive(move || {
        let of_project = here.project_named(&project.read()).into_iter();
        let status: Option<RunStatus> = status.read().parse().ok();
        of_project
            .chain(status.map(|status| status.word()))
            .collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| {
        for filter in [project, status] {
            filter.set(ALL.to_string());
        }
    });
    let nothing = ViewFn::from(move || {
        match on.read().is_empty() {
        true => view! {
            <Empty title=tr!("siteKnowledge.runs.emptyTitle") says=tr!("siteKnowledge.runs.emptyDescription") />
        }
        .into_any(),
        false => view! {
            <Empty title=tr!("siteKnowledge.runs.emptyTitle") says=tr!("siteKnowledge.protocols.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=move |_| clear.run(())>{tr!("siteKnowledge.shared.clear")}</button>
                }) />
        }
        .into_any(),
    }
    });
    let again = Callback::new(move |()| runs.again());
    let row = move |run: RunSeen| {
        let (id, page) = (run.id, here.one(Concept::Protocols, run.protocol_id));
        let href = Signal::derive(move || format!("{}?run={id}", page.get()));
        view! { <RunRow run=run href=href again=again /> }
    };
    view! {
        <FilterBar on=on on_clear=clear>
            <OfProject value=project />
            <Select label=tr!("siteKnowledge.shared.allStatuses") choices=statuses.get_value() value=status />
        </FilterBar>
        <Listing list=runs label=tr!("siteKnowledge.runs.aria") nothing=nothing row=row how_many=how_many />
    }
}

pub fn how_many(shown: usize, total: usize) -> String {
    match shown < total {
        true => tr!("plans.loaded", loaded = shown, total = total),
        false => trn!(
            "front.protocols.runs.one",
            "front.protocols.runs.other",
            total
        ),
    }
}

/// A run on the line of time: how far from the first one it starts, and how long it is, in hundredths of all of it.
#[derive(Debug, Clone, PartialEq)]
struct Bar {
    lane: usize,
    from: f64,
    long: f64,
}

/// Where each run goes, in milliseconds since 1970 for its start and its end. Two that go on together are not on the same
/// line.
fn bars(runs: &[(i64, i64)]) -> Vec<Bar> {
    let first = runs.iter().map(|(from, _)| *from).min().unwrap_or_default();
    let last = runs.iter().map(|(_, to)| *to).max().unwrap_or_default();
    let whole = (last - first).max(1) as f64;
    let mut places: BTreeMap<(i64, usize), i64> = BTreeMap::new();
    for (n, (from, to)) in runs.iter().enumerate() {
        places.insert((*from, n), *to);
    }
    let mut lanes: Vec<i64> = Vec::new();
    let mut all = vec![None; runs.len()];
    for ((from, n), to) in places {
        let free = lanes.iter().position(|until| *until <= from);
        let lane = free.unwrap_or_else(|| {
            lanes.push(0);
            lanes.len() - 1
        });
        lanes[lane] = to.max(from + 1);
        all[n] = Some(Bar {
            lane,
            from: (from - first) as f64 / whole * 100.0,
            long: (to - from).max(0) as f64 / whole * 100.0,
        });
    }
    all.into_iter().flatten().collect()
}

/// The runs that are read, on a line of time.
#[component]
pub fn Timeline(#[prop(into)] runs: Signal<Vec<RunSeen>>) -> impl IntoView {
    let drawn = move || {
        let runs = runs.get();
        let times: Vec<(i64, i64)> = runs.iter().map(times).collect();
        let bars = bars(&times);
        let lanes = bars.iter().map(|bar| bar.lane + 1).max().unwrap_or(1);
        let day = |ms: i64| in_full(&Moment::at(ms));
        let first = times.iter().map(|(from, _)| *from).min()?;
        let last = times.iter().map(|(_, to)| *to).max()?;
        let bars = runs.into_iter().zip(bars).map(|(run, bar)| {
            let (status, state) = (run.status.word(), run.state_name().unwrap_or_default().to_string());
            let title = format!("{status} · {state} · {}", took(&run));
            let style = format!(
                "inset-inline-start: {:.3}%; width: {:.3}%; top: {}px",
                bar.from,
                bar.long,
                bar.lane * 16
            );
            let class = format!("po-time-bar {}", run.status.tone().class());
            // The list says them all, with the same links.
            view! { <a class=class style=style title=title href=format!("?run={}", run.id) tabindex="-1" aria-hidden="true"></a> }
        });
        Some(view! {
            <div class="po-time">
                <div class="po-time-line" style=format!("height: {}px", lanes * 16)>{bars.collect_view()}</div>
                <p><span>{day(first)}</span><span>{day(last)}</span></p>
            </div>
        })
    };
    view! { {drawn} }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_run_has_its_place_on_the_line_of_time() {
        // The last one first, as they are listed. The second goes on while the first starts.
        let bars = bars(&[(80, 100), (40, 90), (0, 40)]);
        let places: Vec<_> = bars.iter().map(|it| (it.lane, it.from, it.long)).collect();
        assert_eq!(places, [(1, 80.0, 20.0), (0, 40.0, 50.0), (0, 0.0, 40.0)]);
    }

    #[test]
    fn a_run_alone_or_that_took_no_time_has_a_place_too() {
        assert_eq!(bars(&[]), []);
        let one = &bars(&[(7, 7)])[0];
        assert_eq!((one.lane, one.from, one.long), (0, 0.0, 0.0));
    }

    #[test]
    fn a_run_is_known_by_the_start_of_its_id() {
        let id: Uuid = "0a1b2c3d-0000-4000-8000-000000000000".parse().unwrap();
        assert_eq!(mark(id), "0a1b2c3d");
    }
}
