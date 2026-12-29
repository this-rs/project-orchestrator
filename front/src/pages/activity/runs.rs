//! What works now: the plans that are carried out, the protocols that run, the conversations that do something.

use std::collections::{HashMap, HashSet};

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::activity::{
    ActiveTaskActivity, ActivitySnapshot, ChatSessionActivity, PlanRunActivity, ProtocolRunActivity,
};
use po_contract::attention::{WavePoint, WavePointStatus, WaveSummaryDto};
use po_contract::conversations::ActivitySeen;
use uuid::Uuid;

use crate::chat::{called, doing, lasts, short_model, ticks};
use crate::moment::{instant, now_ms};
use crate::nav::Concept;
use crate::pages::protocols::runs::by;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Each, Fact, RelativeTime, Row, Rows, Tone, icon, stands, words};

/// What it costs, when it is worth a word.
pub fn cost(usd: f64) -> Option<String> {
    (usd >= 0.005).then(|| format!("${usd:.2}"))
}

/// For how long, while it goes on.
#[component]
pub fn Since(#[prop(into)] from: String) -> impl IntoView {
    instant(&from).map(|from| view! { <GoesOn from=from /> })
}

/// The same, from an instant in milliseconds since 1970.
#[component]
pub fn GoesOn(from: i64) -> impl IntoView {
    let now = RwSignal::new(now_ms());
    ticks(now, Signal::stored(true));
    view! { <span class="po-fact">{icon(lu::LuClock)}<bdi>{move || lasts(now.get() - from)}</bdi></span> }
}

pub fn tone_of(status: WavePointStatus) -> Tone {
    match status {
        WavePointStatus::Done => Tone::Success,
        WavePointStatus::Running => Tone::Progress,
        WavePointStatus::Pending => Tone::Neutral,
        WavePointStatus::Waiting | WavePointStatus::Blocked => Tone::Warning,
        WavePointStatus::Failed => Tone::Danger,
    }
}

/// How many tasks are in each state, in words: what the marks say to whoever does not see them.
pub fn in_words(waves: &[WaveSummaryDto]) -> String {
    let count = |status: WavePointStatus| {
        let points = waves.iter().flat_map(|it| &it.points);
        points.filter(|it| it.status == status).count()
    };
    let said = [
        (WavePointStatus::Done, tr!("ui.status.completed")),
        (WavePointStatus::Running, tr!("ui.status.in_progress")),
        (WavePointStatus::Waiting, tr!("front.now.waiting")),
        (WavePointStatus::Failed, tr!("ui.status.failed")),
        (WavePointStatus::Blocked, tr!("ui.status.blocked")),
        (WavePointStatus::Pending, tr!("ui.status.pending")),
    ];
    let said = said.into_iter().map(|(status, word)| (count(status), word));
    let said = said.filter(|it| it.0 > 0);
    said.map(|(n, word)| format!("{n} {word}"))
        .collect::<Vec<_>>()
        .join(" · ")
}

/// The tasks of a plan, one mark each: those that go together are together.
#[component]
pub fn Marks(waves: Vec<WaveSummaryDto>) -> impl IntoView {
    let says = in_words(&waves);
    let mark = |it: WavePoint| view! { <i class=tone_of(it.status).class()></i> };
    let wave = |it: WaveSummaryDto| view! { <span>{it.points.into_iter().map(mark).collect_view()}</span> };
    (!says.is_empty()).then(|| {
        view! { <span class="po-marks" role="img" aria-label=says.clone() title=says>{waves.into_iter().map(wave).collect_view()}</span> }
    })
}

/// All that a run of a plan can be, by its word on the wire.
pub const RUN_IS: [&str; 7] = [
    "running",
    "completed",
    "completed_with_errors",
    "failed",
    "cancelled",
    "budget_exceeded",
    "interrupted",
];

/// What a run of a plan is, by its word on the wire.
pub fn run_is(status: &str) -> (Tone, String) {
    match status {
        "running" => (Tone::Progress, tr!("siteRest.runner.runState.running")),
        "completed" => (Tone::Success, tr!("siteRest.runner.runState.completed")),
        "completed_with_errors" => (Tone::Warning, tr!("front.now.withErrors")),
        "failed" => (Tone::Danger, tr!("siteRest.runner.runState.failed")),
        "cancelled" => (Tone::Muted, tr!("siteRest.runner.runState.cancelled")),
        "budget_exceeded" => (
            Tone::Warning,
            tr!("siteRest.runner.runState.budgetExceeded"),
        ),
        "interrupted" => (Tone::Warning, tr!("siteRest.runner.runState.interrupted")),
        other => (Tone::Neutral, words::spelled(other)),
    }
}

/// How a run of a plan stands.
pub fn run_stands(status: &str) -> AnyView {
    let (tone, says) = run_is(status);
    view! { <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span> }
        .into_any()
}

/// The assistants of a run, each on its task: its conversation opens over the page.
#[component]
fn AtWork(tasks: Vec<ActiveTaskActivity>) -> impl IntoView {
    let here = Here::using();
    let one = move |it: ActiveTaskActivity| {
        let spent = cost(it.cost_usd);
        let talk = it.session_id.map(|id| {
            let (label, href) = (tr!("front.now.open"), here.leads_to("chat_session", &id.to_string()));
            view! { <a class="po-icon-button" title=label.clone() aria-label=label href=move || href.get()>{icon(lu::LuMessageCircle)}</a> }
        });
        view! {
            <li>{icon(lu::LuBot)}<a class="po-link" href=here.one(Concept::Tasks, it.task_id)><bdi>{it.title}</bdi></a>
                {spent.map(|it| view! { <small>{it}</small> })}{talk}</li>
        }
    };
    let any = !tasks.is_empty();
    any.then(|| view! { <ul class="po-now-tasks">{tasks.into_iter().map(one).collect_view()}</ul> })
}

#[component]
fn PlanRun(it: PlanRunActivity, waves: Vec<WaveSummaryDto>) -> impl IntoView {
    let here = Here::using();
    let href = here.one(Concept::Plans, it.plan_id);
    let href = MaybeProp::derive(move || Some(format!("{}/runner", href.get())));
    let title = it
        .plan_title
        .unwrap_or_else(|| tr!("nomenclature.plans.singular"));
    let progress = tr!(
        "siteOps.runnerHeader.tasksProgress",
        done = it.completed_tasks,
        total = it.total_tasks
    );
    let failed = (it.failed_tasks > 0).then(|| {
        let says = tr!("siteOps.runnerHeader.failed", count = it.failed_tasks);
        view! { <span class=format!("po-status {}", Tone::Danger.class())>{says}</span> }
    });
    let wave =
        (it.current_wave > 0).then(|| tr!("siteOps.runnerHeader.wave", wave = it.current_wave));
    let branch = Some(it.git_branch).filter(|it| !it.is_empty());
    let facts = view! {
        {run_stands(&it.status)}
        <Fact drawing=lu::LuListChecks says=progress />
        {failed}
        {wave.map(|says| view! { <Fact says=says /> })}
        <Since from=it.started_at />
        {cost(it.cost_usd).map(|says| view! { <Fact drawing=lu::LuCoins says=says /> })}
        {branch.map(|says| view! { <Fact drawing=lu::LuGitBranch says=says /> })}
        <Marks waves=waves />
        <AtWork tasks=it.active_tasks />
    };
    view! {
        <Row title=title href=href leading=ViewFnOnce::from(|| icon(Concept::Plans.icon()))
            facts=ViewFnOnce::from(move || facts) />
    }
}

#[component]
fn ProtocolRun(it: ProtocolRunActivity) -> impl IntoView {
    let here = Here::using();
    let href = here.one(Concept::Protocols, it.protocol_id);
    let run = it.run_id;
    let href = MaybeProp::derive(move || Some(format!("{}?run={run}", href.get())));
    let title = it
        .protocol_name
        .unwrap_or_else(|| tr!("nomenclature.protocols.singular"));
    let state = it
        .current_state_name
        .map(|state| tr!("siteKnowledge.tree.inState", state = state));
    let facts = view! {
        {stands("protocol_run", &it.status)}
        {state.map(|says| view! { <Fact drawing=lu::LuFlag says=says /> })}
        <Since from=it.started_at />
        <Fact says=by(&it.triggered_by) />
    };
    view! {
        <Row title=title href=href leading=ViewFnOnce::from(|| icon(Concept::Protocols.icon()))
            facts=ViewFnOnce::from(move || facts) />
    }
}

/// Whether one says the beginning of the other: a name that was made from the first words.
fn starts_as(name: &str, says: &str) -> bool {
    let plain = |it: &str| it.trim_end_matches(['…', '.', ' ']).to_lowercase();
    let (name, says) = (plain(name), plain(says));
    says.starts_with(&name) || name.starts_with(&says)
}

#[component]
fn Talk(it: ChatSessionActivity) -> impl IntoView {
    let here = Here::using();
    let id = it.session_id;
    let named = it.title.as_deref().and_then(called);
    let first = it.preview.as_deref().and_then(called);
    let title = named.clone().or(first.clone());
    let title = title.unwrap_or_else(|| tr!("front.now.untitled"));
    // One that is called by what it began with does not say it twice.
    let says = first.filter(|first| named.as_ref().is_some_and(|it| !starts_as(it, first)));
    let does = doing(&ActivitySeen {
        live: it.activity.live,
        streaming: it.activity.streaming,
        pending_permissions: it.activity.pending_permissions,
        monitors: it.activity.monitors,
        bash_tasks: it.activity.bash_tasks,
        ..Default::default()
    });
    let does = does.map(|it| {
        view! { <span class=format!("po-doing {}", it.tone.class()) title=it.whole><bdi>{it.says}</bdi></span> }
    });
    // Its name comes with the projects of the place, that can be known later.
    let project = it.project_slug.map(|slug| {
        move || {
            let all = here.projects.ready().unwrap_or_default();
            let known = all.into_iter().find(|it| it.slug == slug);
            let says = known.map_or(slug.clone(), |it| it.name);
            view! { <Fact drawing=Concept::Projects.icon() says=says /> }
        }
    });
    let href = here.leads_to("chat_session", &id.to_string());
    let since = instant(&it.updated_at);
    let facts = view! {
        {does}
        {project}
        <Fact drawing=lu::LuCpu says=short_model(&it.model).to_string() />
        {it.cost_usd.and_then(cost).map(|says| view! { <Fact drawing=lu::LuCoins says=says /> })}
    };
    view! {
        <Row title=title href=MaybeProp::derive(move || href.get()) says=says.unwrap_or_default()
            leading=ViewFnOnce::from(|| icon(lu::LuMessageCircle))
            trailing=ViewFnOnce::from(move || since.map(|ms| view! { <RelativeTime ms=ms /> }))
            facts=ViewFnOnce::from(move || facts) />
    }
}

/// The conversation of an assistant that carries out a task is under its plan: it is not one more thing that works.
pub fn apart(mut now: ActivitySnapshot) -> ActivitySnapshot {
    let tasks = now.plan_runs.iter().flat_map(|it| &it.active_tasks);
    let theirs: HashSet<Uuid> = tasks.filter_map(|it| it.session_id).collect();
    now.chat_sessions
        .retain(|it| !theirs.contains(&it.session_id));
    now.counts.chat_sessions = now.chat_sessions.len();
    now.counts.total = now.plan_runs.len() + now.protocol_runs.len() + now.chat_sessions.len();
    now
}

/// All that works, by what it is.
#[component]
pub fn AllThatRuns(
    /// None: it is not known yet.
    #[prop(into)]
    now: Signal<Option<ActivitySnapshot>>,
    /// The tasks of each plan, as marks.
    #[prop(into)]
    waves: Signal<HashMap<Uuid, Vec<WaveSummaryDto>>>,
) -> impl IntoView {
    // For how long is counted from the dates: a row that did not change is not drawn again.
    let now = Memo::new(move |_| {
        let mut now = now.get()?;
        for run in &mut now.plan_runs {
            run.elapsed_secs = 0;
            for task in &mut run.active_tasks {
                task.elapsed_secs = 0;
            }
        }
        for run in &mut now.protocol_runs {
            run.elapsed_secs = 0;
        }
        for talk in &mut now.chat_sessions {
            talk.idle_secs = 0;
        }
        Some(now)
    });
    let plans = Memo::new(move |_| {
        let waves = waves.read();
        let of = |it: &PlanRunActivity| waves.get(&it.plan_id).cloned().unwrap_or_default();
        let runs = now.get().map(|it| it.plan_runs).unwrap_or_default();
        let with = |it: PlanRunActivity| {
            let waves = of(&it);
            (it, waves)
        };
        runs.into_iter().map(with).collect::<Vec<_>>()
    });
    let protocols = Memo::new(move |_| now.get().map(|it| it.protocol_runs).unwrap_or_default());
    let talks = Memo::new(move |_| now.get().map(|it| it.chat_sessions).unwrap_or_default());
    let head = |title: String, count: usize| view! { <h3 class="po-now-kind">{title}<small>{count}</small></h3> };
    view! {
        <Show when=move || !plans.read().is_empty()>
            {move || head(Concept::Plans.name(), plans.read().len())}
            <Rows label=Concept::Plans.name()><Each of=plans row=|(it, waves)| view! { <PlanRun it=it waves=waves /> } /></Rows>
        </Show>
        <Show when=move || !protocols.read().is_empty()>
            {move || head(Concept::Protocols.name(), protocols.read().len())}
            <Rows label=Concept::Protocols.name()><Each of=protocols row=|it| view! { <ProtocolRun it=it /> } /></Rows>
        </Show>
        <Show when=move || !talks.read().is_empty()>
            {move || head(tr!("activity.hub.conversations"), talks.read().len())}
            <Rows label=tr!("activity.hub.conversations")><Each of=talks row=|it| view! { <Talk it=it /> } /></Rows>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_costs_nothing_is_not_said() {
        assert_eq!(cost(0.0), None);
        assert_eq!(cost(1.234).as_deref(), Some("$1.23"));
    }

    #[test]
    fn the_conversation_of_a_task_is_counted_with_its_plan() {
        let [plan, run, task, its, other] = [1, 2, 3, 4, 5].map(Uuid::from_u128);
        let talk = |id: Uuid| {
            json!({"session_id": id, "model": "m", "updated_at": "2026-12-28T10:00:00Z", "idle_secs": 0,
                "message_count": 1, "activity": {"live": true, "streaming": true, "pending_permissions": 0,
                "monitors": 0, "bash_tasks": 0}})
        };
        let now = json!({"generated_at": "2026-12-28T10:00:00Z", "last_event_seq": 1,
            "counts": {"plan_runs": 1, "protocol_runs": 0, "chat_sessions": 2, "total": 3},
            "plan_runs": [{"run_id": run, "plan_id": plan, "status": "running", "started_at": "2026-12-28T10:00:00Z",
                "elapsed_secs": 1, "total_tasks": 1, "completed_tasks": 0, "failed_tasks": 0, "current_wave": 1,
                "cost_usd": 0.0, "tokens_used": 0, "git_branch": "",
                "active_tasks": [{"task_id": task, "title": "One", "status": "in_progress", "elapsed_secs": 1, "cost_usd": 0.0, "session_id": its}]}],
            "protocol_runs": [], "chat_sessions": [talk(its), talk(other)]});
        let now = apart(serde_json::from_value(now).unwrap());
        let talks: Vec<_> = now.chat_sessions.iter().map(|it| it.session_id).collect();
        assert_eq!((talks, now.counts.total), (vec![other], 2));
    }

    #[test]
    fn a_name_made_of_the_first_words_says_them_already() {
        assert!(starts_as(
            "Move the base…",
            "Move the base to the other disk"
        ));
        assert!(starts_as("Move the base", "move the base"));
        assert!(!starts_as(
            "The other disk",
            "Move the base to the other disk"
        ));
    }

    #[test]
    fn the_marks_of_a_plan_are_said_in_words() {
        let point = |status| WavePoint {
            task_id: Uuid::nil(),
            status,
        };
        let waves = [
            WaveSummaryDto {
                wave_number: 1,
                points: vec![point(WavePointStatus::Done), point(WavePointStatus::Done)],
            },
            WaveSummaryDto {
                wave_number: 2,
                points: vec![point(WavePointStatus::Running)],
            },
        ];
        let says = in_words(&waves);
        assert!(says.starts_with("2 ") && says.contains(" · 1 "), "{says}");
        assert_eq!(in_words(&[]), "");
    }
}
